// SPDX-FileCopyrightText: 2026 Jarvis contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native KWin effect that draws the Jarvis reactor directly in the KWin
// compositor. The reactor image is produced by the headless PyQt renderer
// (voice_hud_renderer.py) using the original ReaktorCoreWidget and handed
// over through shared memory. This effect adds no window, no input region and
// no focusable surface, so the desktop remains fully interactive.

#include <kwin/effect/effect.h>
#include <kwin/effect/effecthandler.h>
#include <kwin/opengl/gltexture.h>
#include <kwin/opengl/glframebuffer.h>
#include <kwin/core/rendertarget.h>
#include <kwin/core/renderviewport.h>
#include <kwin/core/output.h>

#include <QByteArray>
#include <QDateTime>
#include <QFile>
#include <QHash>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLoggingCategory>
#include <QMatrix4x4>
#include <QString>
#include <QTimer>

#include <epoxy/gl.h>

#include <memory>
#include <unistd.h>

namespace {

constexpr const char *kSharedDirPrefix = "/dev/shm/jarvis-reactor-";

Q_LOGGING_CATEGORY(KWIN_REACTOR_DIAG, "jarvis_reactor_effect", QtWarningMsg)

void logThrottled(const char *key, const QString &message)
{
    static QHash<QString, qint64> lastLog;
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    auto it = lastLog.find(key);
    if (it == lastLog.end() || now - *it >= 2000) {
        lastLog.insert(key, now);
        qCWarning(KWIN_REACTOR_DIAG) << message;
    }
}

QString sharedDir()
{
    return QStringLiteral("%1%2").arg(QLatin1String(kSharedDirPrefix)).arg(getuid());
}

bool readHeader(QJsonObject *header)
{
    QFile file(QStringLiteral("%1/header.json").arg(sharedDir()));
    if (!file.open(QIODevice::ReadOnly))
        return false;
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll());
    if (!doc.isObject())
        return false;
    *header = doc.object();
    return !header->isEmpty();
}

bool readFrame(const QJsonObject &header, QImage *image)
{
    const QString name = header.value(QStringLiteral("frame")).toString();
    if (name.isEmpty()) {
        logThrottled("frame-name", "header has no frame name; cannot read the reactor frame");
        return false;
    }
    const int width = header.value(QStringLiteral("width")).toInt();
    const int height = header.value(QStringLiteral("height")).toInt();
    if (width <= 0 || height <= 0) {
        logThrottled("frame-size", QString("invalid frame dimensions %1x%2").arg(width).arg(height));
        return false;
    }

    QFile file(QStringLiteral("%1/%2").arg(sharedDir()).arg(name));
    if (!file.open(QIODevice::ReadOnly)) {
        logThrottled("frame-open", "missing frame file: " + file.fileName());
        return false;
    }
    const QByteArray data = file.read(static_cast<int>(width) * height * 4);
    const int expected = width * height * 4;
    if (data.size() != expected) {
        logThrottled("frame-bytes",
                     QString("frame %1 has %2 bytes, expected %3")
                         .arg(name).arg(data.size()).arg(expected));
        return false;
    }

    *image = QImage(reinterpret_cast<const uchar *>(data.constData()), width, height,
                    width * 4,
                    QImage::Format::Format_ARGB32_Premultiplied).copy();
    if (image->isNull()) {
        logThrottled("frame-image", "invalid QImage after decoding frame " + name);
        return false;
    }
    return true;
}

} // namespace

class JarvisReactorEffect : public KWin::Effect
{
public:
    explicit JarvisReactorEffect(QObject *parent = nullptr);
    ~JarvisReactorEffect() override;

    bool paintScreen(const KWin::RenderTarget &renderTarget,
                     const KWin::RenderViewport &viewport,
                     int mask, const KWin::Region &deviceRegion,
                     KWin::LogicalOutput *screen) override;

private:
    bool ensureGl();
    void drawQuad(const KWin::RenderTarget &renderTarget,
                  const QJsonObject &header, const KWin::GLTexture &texture);

    QTimer m_refresh;
    GLuint m_program = 0;
    GLuint m_vao = 0;
    GLuint m_vbo = 0;
    bool m_glReady = false;
    std::unique_ptr<KWin::GLTexture> m_texture;
    QSize m_textureSize;
    quint32 m_seq = 0;
};

JarvisReactorEffect::JarvisReactorEffect(QObject *parent)
    : KWin::Effect(parent)
{
    // The renderer publishes ~30 fps. Ask KWin to repaint while the HUD is
    // visible; when it is hidden the timer still wakes but does not repaint.
    m_refresh.setInterval(33);
    connect(&m_refresh, &QTimer::timeout, this, [this]() {
        if (KWin::effects == nullptr)
            return;
        QJsonObject header;
        if (!readHeader(&header))
            return;
        if (header.value(QStringLiteral("visible")).toInt() == 1
            && header.value(QStringLiteral("opacity")).toDouble() > 0.001) {
            KWin::effects->addRepaintFull();
        }
    });
    m_refresh.start();
    logThrottled("init", "JarvisReactorEffect constructed; repaint timer started");
}

JarvisReactorEffect::~JarvisReactorEffect() = default;

bool JarvisReactorEffect::ensureGl()
{
    if (m_glReady)
        return true;
    if (KWin::effects == nullptr || !KWin::effects->isOpenGLCompositing()) {
        logThrottled("compositing",
                     "OpenGL compositing is unavailable; the effect cannot draw");
        return false;
    }

    // Plasma 6.8 dropped desktop OpenGL and uses OpenGL ES. The effect must
    // compile GLSL ES 3.00 for that context, while remaining usable with
    // desktop GL 3.3+ on older KWin builds.
    const bool desktopGL = epoxy_is_desktop_gl();
    const char *vertexSource = desktopGL
        ? R"(#version 330 core
layout(location = 0) in vec2 aPos;
uniform vec2 uScreenSize;
uniform vec4 uRect;
uniform mat4 uTexMatrix;
out vec2 vUV;
void main() {
    vec2 screen = aPos * 0.5 + 0.5;
    vec2 target = mix(uRect.xy, uRect.xy + uRect.zw, screen);
    gl_Position = vec4(target * 2.0 / uScreenSize - 1.0, 0.0, 1.0);
    vUV = (uTexMatrix * vec4(aPos * 0.5 + 0.5, 0.0, 1.0)).xy;
}
)"
        : R"(#version 300 es
layout(location = 0) in vec2 aPos;
uniform vec2 uScreenSize;
uniform vec4 uRect;
uniform mat4 uTexMatrix;
out vec2 vUV;
void main() {
    vec2 screen = aPos * 0.5 + 0.5;
    vec2 target = mix(uRect.xy, uRect.xy + uRect.zw, screen);
    gl_Position = vec4(target * 2.0 / uScreenSize - 1.0, 0.0, 1.0);
    vUV = (uTexMatrix * vec4(aPos * 0.5 + 0.5, 0.0, 1.0)).xy;
}
)";

    const char *fragmentSource = desktopGL
        ? R"(#version 330 core
in vec2 vUV;
uniform sampler2D uTex;
uniform float uOpacity;
out vec4 fragColor;
void main() {
    vec4 color = texture(uTex, vUV);
    fragColor = vec4(color.rgb * uOpacity, color.a * uOpacity);
}
)"
        : R"(#version 300 es
precision mediump float;
in vec2 vUV;
uniform sampler2D uTex;
uniform float uOpacity;
out vec4 fragColor;
void main() {
    vec4 color = texture(uTex, vUV);
    fragColor = vec4(color.rgb * uOpacity, color.a * uOpacity);
}
)";

    auto compile = [desktopGL](GLenum type, const char *source) {
        GLuint shader = glCreateShader(type);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint ok = GL_FALSE;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
            logThrottled("shader",
                         QString("shader compile failed (desktopGL=%1): %2")
                             .arg(desktopGL ? 1 : 0)
                             .arg(QString::fromUtf8(log)));
            glDeleteShader(shader);
            return GLuint(0);
        }
        return shader;
    };

    const GLuint vertex = compile(GL_VERTEX_SHADER, vertexSource);
    const GLuint fragment = compile(GL_FRAGMENT_SHADER, fragmentSource);
    if (vertex == 0 || fragment == 0) {
        if (vertex != 0)
            glDeleteShader(vertex);
        if (fragment != 0)
            glDeleteShader(fragment);
        return false;
    }
    m_program = glCreateProgram();
    glAttachShader(m_program, vertex);
    glAttachShader(m_program, fragment);
    glLinkProgram(m_program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint linked = GL_FALSE;
    glGetProgramiv(m_program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024];
        glGetProgramInfoLog(m_program, sizeof(log), nullptr, log);
        logThrottled("shader",
                     QString("program link failed (desktopGL=%1): %2")
                         .arg(desktopGL ? 1 : 0)
                         .arg(QString::fromUtf8(log)));
        glDeleteProgram(m_program);
        m_program = 0;
        return false;
    }

    const GLfloat vertices[] = {
        -1.0f, -1.0f,
        1.0f, -1.0f,
        -1.0f, 1.0f,
        -1.0f, 1.0f,
        1.0f, -1.0f,
        1.0f, 1.0f,
    };
    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);
    glGenBuffers(1, &m_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(GLfloat) * 2, reinterpret_cast<void *>(0));
    glBindVertexArray(0);

    m_glReady = true;
    const GLubyte *version = glGetString(GL_VERSION);
    logThrottled("gl", QString("GL ready: desktopGL=%1 version=%2")
                     .arg(desktopGL ? 1 : 0)
                     .arg(version ? QString::fromUtf8(reinterpret_cast<const char *>(version))
                                  : QStringLiteral("unknown")));
    return true;
}

bool JarvisReactorEffect::paintScreen(const KWin::RenderTarget &renderTarget,
                                      const KWin::RenderViewport &viewport,
                                      int mask, const KWin::Region &deviceRegion,
                                      KWin::LogicalOutput *screen)
{
    logThrottled("paint",
                 QString("paintScreen: screen=%1 renderTarget=%2x%3 viewport=%4x%5 mask=%6 region=%7")
                     .arg(screen ? screen->name() : QStringLiteral("null"))
                     .arg(renderTarget.size().width()).arg(renderTarget.size().height())
                     .arg(viewport.deviceSize().width()).arg(viewport.deviceSize().height())
                     .arg(mask).arg(deviceRegion.isEmpty() ? 0 : 1));

    if (!KWin::effects->paintScreen(renderTarget, viewport, mask, deviceRegion, screen)) {
        logThrottled("paint-base", "base paintScreen returned false");
        return false;
    }

    QJsonObject header;
    QImage image;
    if (!readHeader(&header)) {
        logThrottled("header", "header.json is missing or invalid");
        return true;
    }
    if (!readFrame(header, &image))
        return true;
    if (header.value(QStringLiteral("visible")).toInt() != 1) {
        logThrottled("visible", "header visible != 1; not drawing");
        return true;
    }
    if (header.value(QStringLiteral("opacity")).toDouble() <= 0.001) {
        logThrottled("opacity", "header opacity <= 0.001; not drawing");
        return true;
    }
    if (screen == nullptr) {
        logThrottled("screen-null", "paintScreen received a null LogicalOutput");
        return true;
    }

    const QString screenName = header.value(QStringLiteral("screen")).toString();
    if (screenName.isEmpty()) {
        logThrottled("screen-name", "header screen name is empty; not drawing");
        return true;
    }
    if (screen->name() != screenName) {
        logThrottled("screen-mismatch",
                     QString("screen mismatch: header=%1 kwin=%2")
                         .arg(screenName).arg(screen->name()));
        return true;
    }
    // The header publishes physical output pixels (screen_width/screen_height)
    // from the real desktop output metadata. Compare against KWin's pixel size,
    // not the millimetre physicalSize() measurement, so both sides use the same
    // coordinate system.
    const int headerWidth = header.value(QStringLiteral("screen_width")).toInt();
    const int headerHeight = header.value(QStringLiteral("screen_height")).toInt();
    if (headerWidth != screen->pixelSize().width()
            || headerHeight != screen->pixelSize().height()) {
        logThrottled("dimension-mismatch",
                     QString("dimension mismatch: header=%1x%2 kwinPixelSize=%3x%4")
                         .arg(headerWidth).arg(headerHeight)
                         .arg(screen->pixelSize().width())
                         .arg(screen->pixelSize().height()));
        return true;
    }

    if (!ensureGl())
        return true;

    const quint32 seq = static_cast<quint32>(header.value(QStringLiteral("seq")).toInt());
    const QSize size(image.width(), image.height());
    if (!m_texture || m_seq != seq || m_textureSize != size) {
        m_texture = KWin::GLTexture::upload(image);
        if (!m_texture) {
            logThrottled("texture", "KWin::GLTexture::upload failed");
            return true;
        }
        m_seq = seq;
        m_textureSize = size;
        logThrottled("texture-ready",
                     QString("texture ready: %1x%2 seq=%3").arg(size.width()).arg(size.height()).arg(seq));
    }

    drawQuad(renderTarget, header, *m_texture);
    return true;
}

void JarvisReactorEffect::drawQuad(const KWin::RenderTarget &renderTarget,
                                   const QJsonObject &header,
                                   const KWin::GLTexture &texture)
{
    KWin::GLFramebuffer *framebuffer = renderTarget.framebuffer();
    if (framebuffer == nullptr) {
        logThrottled("fbo", "render target has no framebuffer; not drawing");
        return;
    }

    const int frameWidth = header.value(QStringLiteral("width")).toInt();
    const int frameHeight = header.value(QStringLiteral("height")).toInt();
    const int coreSize = header.value(QStringLiteral("core_size")).toInt();
    const int rectSize = coreSize > 0 ? coreSize : frameWidth;
    if (rectSize <= 0 || frameWidth <= 0 || frameHeight <= 0) {
        logThrottled("quad",
                     QString("invalid quad geometry: frame=%1x%2 core_size=%3")
                         .arg(frameWidth).arg(frameHeight).arg(coreSize));
        return;
    }
    if (coreSize <= 0) {
        logThrottled("quad",
                     QString("core_size missing; using frame width %1 for the quad")
                         .arg(frameWidth));
    } else if (coreSize != frameWidth || coreSize != frameHeight) {
        logThrottled("quad",
                     QString("core_size %1 differs from frame %2x%3")
                         .arg(coreSize).arg(frameWidth).arg(frameHeight));
    }

    // Save/restore the framebuffer binding instead of binding 0. KWin 6.8
    // expects the render target to remain the current target for the rest of
    // the paint pass; leaving the default framebuffer bound can make the
    // compositor discard the effect draw.
    KWin::GLFramebuffer::pushFramebuffer(framebuffer);
    struct RestoreFramebuffer {
        ~RestoreFramebuffer() { KWin::GLFramebuffer::popFramebuffer(); }
    } restore;

    GLint viewport[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, viewport);
    const QSize size = renderTarget.size();
    glViewport(0, 0, size.width(), size.height());
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_BLEND);
    // The renderer publishes ARGB32_Premultiplied data.
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

    glUseProgram(m_program);
    const GLint screenSize = glGetUniformLocation(m_program, "uScreenSize");
    const GLint rect = glGetUniformLocation(m_program, "uRect");
    const GLint opacity = glGetUniformLocation(m_program, "uOpacity");
    const GLint texMatrix = glGetUniformLocation(m_program, "uTexMatrix");
    const GLint tex = glGetUniformLocation(m_program, "uTex");
    if (screenSize < 0 || rect < 0 || opacity < 0 || texMatrix < 0 || tex < 0) {
        logThrottled("uniforms",
                     "shader uniform binding failed (location == -1)");
        glUseProgram(0);
        glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
        return;
    }

    const float screenSizeValue[2] = { static_cast<float>(size.width()),
                                      static_cast<float>(size.height()) };
    const float rectValue[4] = {
        static_cast<float>(header.value(QStringLiteral("core_x")).toInt()),
        static_cast<float>(header.value(QStringLiteral("core_y")).toInt()),
        static_cast<float>(rectSize),
        static_cast<float>(rectSize),
    };
    glUniform2f(screenSize, screenSizeValue[0], screenSizeValue[1]);
    glUniform4fv(rect, 1, rectValue);
    glUniform1f(opacity, header.value(QStringLiteral("opacity")).toDouble());
    glUniformMatrix4fv(texMatrix, 1, GL_FALSE,
                      texture.matrix(KWin::NormalizedCoordinates).constData());
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture.texture());
    // KWin's GLTexture::upload() leaves the texture parameters at their
    // defaults. The default MIN_FILTER is GL_NEAREST_MIPMAP_LINEAR, but this
    // texture has no mipmaps, so it is incomplete; sampling an incomplete
    // texture returns opaque black. The reported black rectangle is exactly
    // this state. Set NEAREST/clamp before sampling (the texture is recreated
    // whenever the frame sequence changes, so set them per draw).
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glUniform1i(tex, 0);

    glBindVertexArray(m_vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);

    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    logThrottled("draw",
                 QString("draw reached: screen=%1 rect=%2,%3 size=%4 opacity=%5 tex=%6x%7 seq=%8")
                     .arg(renderTarget.size().width()).arg(header.value("core_x").toInt())
                     .arg(header.value("core_y").toInt()).arg(rectSize)
                     .arg(header.value("opacity").toDouble())
                     .arg(texture.width()).arg(texture.height())
                     .arg(header.value("seq").toInt()));
}

KWIN_EFFECT_FACTORY(JarvisReactorEffect, "metadata.json")

#ifdef JARVIS_KWIN_AUTOMOC
// AUTOMOC: the factory class is defined in this translation unit and the
// KWIN_EFFECT_FACTORY metadata is generated from the embedded JSON.
#include "jarvis_reactor_effect.moc"
#endif
