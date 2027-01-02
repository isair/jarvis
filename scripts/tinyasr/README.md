# Apple Silicon runtime

[Installation and language support](../../docs/CONFIGURATION.md#experimental-tinyasr)

The installer extracts a pinned Git tree from [TinyASR](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84).
The source and model files carry the upstream Apache 2.0 licence. The installation
includes that licence. The upstream VAD is Silero (MIT). The Jarvis patch exposes
a short candidate score and a callback before token search. Keep the callback
alive until file destruction. Its borrowed arrays are only valid within the call.
The local build targets this CPU. Keep the installer and runtime version together.

The three JSON arrays of float32 values contain linear classifier coefficients with a
final bias. Training uses command and conversational scripts read by synthetic
Mac voices, including speed and noise variants. The spectral screen scores
408 features from 24 log mel bands over the speech onset. The general command
and name-prefix classifiers use 2,560 features from four temporal means and
one standard deviation across English encoder frames. A positive decision
reuses those frames for search. Rejection can cost a second encoder pass.
The routing scores are independent of the intent judge and confer no permission
to act. No training audio, transcripts or user profiles are installed.

Use a fresh temporary HOME for build verification. Supply CARGO_HOME and
RUSTUP_HOME from the development environment. Confirm that the configured
listener selects TinyASR, returns no text for silence and transcribes local
16 kHz mono speech. Use file replay with intercepted dispatch for evaluation.
