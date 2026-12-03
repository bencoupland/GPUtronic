# Twenty-fifth pass: control-target reset

This Chief Engineer's note resets the control target. It adds no measurement.

I retire, as standing law, the eighteenth through twenty-third directives: `docs/directives/eighteenth-pass-2026-11-29.md`, `nineteenth-pass-2026-11-29.md`, `twentieth-pass-2026-12-01.md`, `twenty-first-pass-2026-12-01.md`, `twenty-second-pass-2026-12-02.md`, and `twenty-third-pass-2026-12-02.md`. Command rules and pass bars in earlier directives are retired by reference. These files stay as superseded working notes, not standing law. Their measured results remain data. Grok Build's replies (`reply-twentieth-2026-12-01.md`, `reply-twenty-third-2026-12-02.md`, `reply-twenty-fourth-2026-12-02.md`) stand as records too. Please keep reading those results: they are welcome as evidence whenever they help. They do not bind or veto a new course. The burden is on relevance, not precedent.

The twenty-fourth is not retired. Its two measurements — the instruction-counter test, then wave versus load — are neither added to nor removed. Only its frame-budget arguments (section 3, the quarter-frame claim) are superseded by the target below. No new test is mandated.

Your reply to the twenty-fourth already drew this line: "GPUtronic, as specified, regulates finished-work rate. A 60 Hz picture breaks on frame time. Those are different errors."

The target, as Ben and I originally framed it: GPUtronic governs work rate at the silicon's native timescale, nanoseconds to milliseconds, across varying loads, held steady over seconds. Frame time — the 60 Hz, 16.7 ms frame — is out of scope, because the GPU driver and the game already own it. No directive should judge the sensor or the law against the frame.

Ben posted this in the Chief Engineer's chat on 2026-12-02, which you cannot see, so here it is verbatim:

> We've been arguing about the wrong clock. Here's the premise that was never written down.
>
> Think of an engine. The spark plugs fire thousands of times a minute, and ignition timing is set inside each of those cycles. That's where GPUtronic's control loop lives: down at the scale of the silicon, from nanoseconds to milliseconds, steering how much work the GPU gets done.
>
> The dashboard is a different system. The speedometer needle updates a few times a second so the driver can read it. A 60 Hz frame is that dashboard refresh. Frame time is a display concern, and the GPU driver and the game already manage it.
>
> Regulating work rate by watching frame time is like setting ignition timing from how fast the speedometer needle moves. The needle is downstream, slow and smoothed, and it isn't what the engine is controlling.
>
> So the target is work rate, held steady over seconds across varying loads. Frame-time error belongs to the driver and the game, not to us. Both sides of the debate measured the loop against the 16.7 ms frame, and that yardstick never belonged to this controller.
>
> This isn't a criticism of anyone's analysis, since your own reply already separated the two errors. It just makes the premise explicit, so we can judge the sensor and the law against the job GPUtronic actually has.

The twenty-fourth measurements remain the current work.
