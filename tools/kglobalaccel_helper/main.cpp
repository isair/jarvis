// Jarvis native KGlobalAccel hold-to-talk helper.
// Emits JSON Lines on stdout:
//   {"event":"ready", ...}
//   {"event":"press"}
//   {"event":"release"}
// Registration diagnostics (requested vs actual shortcut, component/action,
// conflicts/autoloading) and signal events go to stderr with timestamps.
// The helper refuses to emit ready if the registered shortcut does not match
// the requested key.

#include <QGuiApplication>
#include <QAction>
#include <QKeySequence>
#include <QJsonObject>
#include <QJsonDocument>
#include <QDebug>
#include <QTimer>
#include <QObject>
#include <QCoreApplication>
#include <QDateTime>
#include <QList>
#include <cstdio>
#include <csignal>
#include <atomic>

#include <KF6/KGlobalAccel/kglobalaccel.h>

namespace {

QAction *g_action = nullptr;
KGlobalAccel *g_kga = nullptr;
std::atomic<bool> g_terminate{false};

void log_line(const QString &message)
{
    const QString timestamp = QDateTime::currentDateTime().toString(Qt::ISODateWithMs);
    fprintf(stderr, "[KGLOBALACCEL] %s pid=%lld %s\n",
            timestamp.toUtf8().constData(),
            static_cast<long long>(QCoreApplication::applicationPid()),
            message.toUtf8().constData());
    fflush(stderr);
}

void handle_signal(int) { g_terminate.store(true); }

void emit_json(const QJsonObject &obj)
{
    const QByteArray line = QJsonDocument(obj).toJson(QJsonDocument::Compact) + '\n';
    if (fwrite(line.data(), 1, line.size(), stdout) < 0) {
        qWarning() << "failed to write helper output";
    }
    fflush(stdout);
}

QString describe_key(const QKeySequence &sequence)
{
    if (sequence.isEmpty())
        return QStringLiteral("<invalid>");
    return QStringLiteral("%1 (keycode=%2)")
        .arg(sequence.toString())
        .arg(sequence[0].toCombined());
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
    const QKeySequence requested_seq(shortcut);
    log_line(QString("requested=%1 parsed=%2")
                .arg(shortcut, describe_key(requested_seq)));

    auto *action = new QAction(&app);
    action->setObjectName(QStringLiteral("jarvis_ptt"));
    action->setText(QStringLiteral("Jarvis Push-to-Talk"));
    // KGlobalAccel's makeActionId() falls back to QGuiApplication::
    // applicationDisplayName() when this property is empty. Set it explicitly
    // so the helper has a stable, human-friendly component/action id.
    action->setProperty("componentName", QStringLiteral("jarvis-kglobalaccel-helper"));
    action->setProperty("componentDisplayName", QStringLiteral("Jarvis"));
    log_line(QString("objectName=%1 component=%2 display=%3")
                .arg(action->objectName(),
                     action->property("componentName").toString(),
                     action->property("componentDisplayName").toString()));

    auto *kga = KGlobalAccel::self();
    if (!kga) {
        log_line("ERROR KGlobalAccel::self() unavailable");
        return 2;
    }

    QObject::connect(kga, &KGlobalAccel::globalShortcutActiveChanged,
                     [action](QAction *, bool active) {
        log_line(QString("active=%1 event=%2")
                    .arg(active ? "true" : "false",
                         active ? "press" : "release"));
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
            log_line("shutting down, requesting shortcut unregister");
            kga->removeAllShortcuts(action);
        }
        log_line("shutdown complete");
    });

    // NoAutoloading avoids a previously saved assignment for this component/
    // action replacing the requested key. The actual shortcut is verified
    // below; a mismatch is a hard error, not a silent wrong key.
    const bool ok = kga->setShortcut(
        action, QList<QKeySequence>{requested_seq}, KGlobalAccel::NoAutoloading);
    log_line(QString("setShortcut result=%1 loadFlag=NoAutoloading").arg(ok));
    if (!ok) {
        log_line("ERROR setShortcut failed");
        return 3;
    }

    const QList<QKeySequence> actual = kga->shortcut(action);
    log_line(QString("actual_count=%1").arg(actual.size()));
    for (int i = 0; i < actual.size(); ++i) {
        log_line(QString("actual[%1]=%2").arg(i).arg(describe_key(actual[i])));
    }
    const bool match = !actual.isEmpty() && actual.first() == requested_seq;
    if (!match) {
        log_line("ERROR registered shortcut does not match requested; "
                 "refusing ready (autoload/conflict?)");
        return 4;
    }
    log_line("registration verified: requested==actual");

    QJsonObject ready;
    ready["event"] = "ready";
    ready["shortcut"] = shortcut;
    ready["requested"] = shortcut;
    ready["actual"] = actual.first().toString();
    ready["key_code"] = actual.first()[0].toCombined();
    ready["match"] = true;
    ready["component"] = QStringLiteral("jarvis-kglobalaccel-helper");
    ready["action"] = QStringLiteral("jarvis_ptt");
    emit_json(ready);
    log_line("ready");
    return app.exec();
}