// Jarvis native KGlobalAccel hold-to-talk helper.
// Emits JSON Lines on stdout:
//   {"event":"ready", ...}
//   {"event":"press"}
//   {"event":"release"}
// Registers a single global QAction via KGlobalAccel and forwards its
// press/release state. Registration and shutdown diagnostics go to stderr.

#include <QGuiApplication>
#include <QAction>
#include <QKeySequence>
#include <QJsonObject>
#include <QJsonDocument>
#include <QDebug>
#include <QTimer>
#include <QObject>
#include <cstdio>
#include <csignal>
#include <atomic>

#include <KF6/KGlobalAccel/kglobalaccel.h>

namespace {

QAction *g_action = nullptr;
KGlobalAccel *g_kga = nullptr;
std::atomic<bool> g_terminate{false};

void handle_signal(int) { g_terminate.store(true); }

void emit_json(const QJsonObject &obj)
{
    const QByteArray line = QJsonDocument(obj).toJson(QJsonDocument::Compact) + '\n';
    if (fwrite(line.data(), 1, line.size(), stdout) < 0) {
        qWarning() << "failed to write helper output";
    }
    fflush(stdout);
}

} // namespace

int main(int argc, char **argv)
{
    // QAction and KGlobalAccel's action metadata require a QGuiApplication.
    // The helper is headless: offscreen keeps it from needing a window or a
    // compositor connection while still connecting to kglobalacceld over D-Bus.
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QGuiApplication app(argc, argv);

    const QString shortcut = argc > 1 ? QString::fromLocal8Bit(argv[1]) : QStringLiteral("F9");

    auto *action = new QAction(&app);
    action->setObjectName(QStringLiteral("jarvis_ptt"));
    action->setText(QStringLiteral("Jarvis Push-to-Talk"));
    // KGlobalAccel's makeActionId() falls back to QGuiApplication::
    // applicationDisplayName() when this property is empty. Set it explicitly
    // so the helper has a stable, human-friendly component/action id.
    action->setProperty("componentName", QStringLiteral("jarvis-kglobalaccel-helper"));
    action->setProperty("componentDisplayName", QStringLiteral("Jarvis"));

    auto *kga = KGlobalAccel::self();
    if (!kga) {
        qCritical() << "KGlobalAccel::self() unavailable";
        return 2;
    }

    QObject::connect(kga, &KGlobalAccel::globalShortcutActiveChanged,
                     [action](QAction *, bool active) {
        QJsonObject obj;
        obj["event"] = active ? "press" : "release";
        emit_json(obj);
    });

    g_action = action;
    g_kga = kga;
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGINT, handle_signal);

    // The signal handler only sets an atomic flag; the Qt event loop performs
    // the unregister and shutdown on the main thread.
    auto *watchdog = new QTimer(&app);
    watchdog->setInterval(100);
    QObject::connect(watchdog, &QTimer::timeout, &app, [&app, watchdog] {
        if (g_terminate.load()) {
            watchdog->stop();
            app.quit();
        }
    });
    watchdog->start();

    QObject::connect(&app, &QCoreApplication::aboutToQuit, [kga, action] {
        if (kga && action) {
            kga->removeAllShortcuts(action);
        }
        fprintf(stderr, "helper: shutting down, shortcut unregistered\n");
        fflush(stderr);
    });

    fprintf(stderr, "helper: registering component=%s action=%s shortcut=%s\n",
            qPrintable(action->property("componentName").toString()),
            qPrintable(action->objectName()),
            qPrintable(shortcut));
    fflush(stderr);

    const bool ok = kga->setGlobalShortcut(action, QKeySequence(shortcut));
    if (!ok) {
        qCritical() << "setGlobalShortcut failed for" << shortcut;
        return 3;
    }

    QJsonObject ready;
    ready["event"] = "ready";
    ready["shortcut"] = shortcut;
    ready["component"] = QStringLiteral("jarvis-kglobalaccel-helper");
    ready["action"] = QStringLiteral("jarvis_ptt");
    emit_json(ready);
    fprintf(stderr, "helper: ready shortcut=%s component=jarvis-kglobalaccel-helper action=jarvis_ptt\n",
            qPrintable(shortcut));
    fflush(stderr);

    return app.exec();
}