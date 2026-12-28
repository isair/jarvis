// Jarvis native KGlobalAccel hold-to-talk helper.
// Emits JSON Lines on stdout:
//   {"event":"press"}
//   {"event":"release"}
// Registers a single global QAction and forwards its press/release state.

#include <QCoreApplication>
#include <QAction>
#include <QKeySequence>
#include <QDebug>
#include <QJsonObject>
#include <QJsonDocument>

#include <KF6/GlobalAccel/globalaccel.h>
#include <KF6/GlobalAccel/kglobalaccel.h>

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);

    // Optional shortcut override from argv[1]; default Ctrl+Space-ish F9.
    const QString shortcut = argc > 1 ? QString::fromLocal8Bit(argv[1]) : QStringLiteral("F9");

    auto *action = new QAction(&app);
    action->setShortcut(QKeySequence(shortcut));

    // Register globally via KGlobalAccel. The component path is the helper's
    // D-Bus path; context is a stable Jarvis context id.
    const QString component = QStringLiteral("jarvis-kglobalaccel-helper");
    const QString context = QStringLiteral("jarvis_ptt");
    KGlobalAccel::setGlobalShortcut(
        action,
        {QKeySequence(shortcut)},
        {},
        {},
        component,
        context
    );

    QObject::connect(action, &QAction::globalShortcutActiveChanged,
                     [action](QAction *, bool active) {
        QJsonObject obj;
        obj["event"] = active ? "press" : "release";
        QByteArray line = QJsonDocument(obj).toJson(QJsonDocument::Compact) + '\n';
        if (fwrite(line.data(), 1, line.size(), stdout) < 0) {
            qWarning() << "failed to write helper output";
        }
        fflush(stdout);
    });

    return app.exec();
}
