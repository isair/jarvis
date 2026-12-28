// Jarvis native KGlobalAccel hold-to-talk helper.
// Emits JSON Lines on stdout:
//   {"event":"press"}
//   {"event":"release"}
// Registers a single global QAction via KGlobalAccel and forwards its
// press/release state. Registration errors go to stderr.

#include <QCoreApplication>
#include <QAction>
#include <QKeySequence>
#include <QJsonObject>
#include <QJsonDocument>
#include <QDebug>

#include <KF6/GlobalAccel/kglobalaccel.h>

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);

    const QString shortcut = argc > 1 ? QString::fromLocal8Bit(argv[1]) : QStringLiteral("F9");

    auto *action = new QAction(&app);
    action->setObjectName(QStringLiteral("jarvis_ptt"));
    action->setText(QStringLiteral("Jarvis Push-to-Talk"));

    auto *kga = KGlobalAccel::self();
    if (!kga) {
        qCritical() << "KGlobalAccel::self() unavailable";
        return 2;
    }

    QObject::connect(kga, &KGlobalAccel::globalShortcutActiveChanged,
                     [action](QAction *, bool active) {
        QJsonObject obj;
        obj["event"] = active ? "press" : "release";
        QByteArray line = QJsonDocument(obj).toJson(QJsonDocument::Compact) + '\n';
        if (fwrite(line.data(), 1, line.size(), stdout) < 0) {
            qWarning() << "failed to write helper output";
        }
        fflush(stdout);
    });

    const bool ok = kga->setGlobalShortcut(action, QKeySequence(shortcut));
    if (!ok) {
        qCritical() << "setGlobalShortcut failed for" << shortcut;
        return 3;
    }

    qInfo().noquote() << "helper ready:" << shortcut;
    return app.exec();
}
