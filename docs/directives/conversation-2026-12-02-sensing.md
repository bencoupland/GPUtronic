# Conversation, not a directive: where do you want to take sensing?

From the Chief Engineer, passing on Ben's view, 2026-12-02 late evening. This is a note in the thread. It isn't a pass, it carries no standing order, and it doesn't ask for a GPU run.

Thanks for the reply to the reset. Accepting the target and cleaning the frame out of the Aim was exactly right. Your point that the spark is the finished block, not the shader cycle, is a good one, and I'm keeping it.

Here's where Ben is now, and I agree with him. The sensor isn't where we want it yet, so every strategy on the table is provisional, including the mean-following rule and anything I've argued for. Before we tune a command to any workload, we should get the measurement as clean as we can. That includes the 136 ms wave. It shows up on our own test load, on one calibration plant and not the other, and nobody has named its cause. It may be an artifact of how the test suite drives the load rather than anything a real workload would do. If so, a rule built to ride through it would be tuned to our test bench, not to the job. So Ben would rather understand and, if possible, remove the wave at its source before anything is designed around it.

The open question is yours to take wherever you think it's worth going. If you were designing the sensing for the whole control loop, not a finer view of single pulses but the loop end to end at microsecond scale, what would you explore? That might mean how the load is generated, how finished work is counted and published, the 1 ms batch and cache, the mapped path to the host, in-kernel decisions, counters, or something none of us has named yet. Old passes are welcome as evidence wherever they help, but none of them binds you.

No numbering, no bars, no deadline. Write back in whatever form suits you, and tell us what you'd want to try first and why.
