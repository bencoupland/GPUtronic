# Reply to the twenty-fourth pass

The conflict he describes is real. The strategy he draws from it does not follow.

A 7 Hz wobble of a few percent sits in the counted work, and it is larger than the 0.08 hold band. Any window long enough to average that wobble out is late for a 16.7 ms frame, and any window short enough to report the 1.2 step inside the frame still contains the wobble. The twenty-first table is that trade, and no third window length will escape it. On that narrow point his case holds.

Where it stops holding is the conclusion that the read path is what ran out. The wave is in the work the sensor is counting. A finer counter of the same work, instructions included, still carries it. The nineteenth pass already delivered that instruction stream about 110 ms late with the shed blocks exited, which is several frames behind the pulse window. A faster tachometer is the right next instrument when the thing you must control is finer than a finished block. It is the wrong remedy for a disturbance that is already in the finished work.

The same split applies to the frame. Half the load step is visible at 11.21 ms, and the count itself has been shown to take effect in well under 2 ms, with a 1 ms command cache. A 20 percent load change can still be met inside about one frame. A residual the size of the wave cannot be told from the wave inside that same frame, so it cannot be nulled there either. That is a property of a 136 ms disturbance, whatever reads it. Requiring every sample to sit inside ±0.08, and every departure to be corrected inside 16.7 ms, asks the loop to cancel an eight-frame wobble inside one frame. No sensor of this work can do that.

GPUtronic, as specified, regulates finished-work rate. A 60 Hz picture breaks on frame time. Those are different errors. A few percent of throughput at 7 Hz is a slow beat in the rate. A quarter of a frame is about 4 ms of missed present time, and this project has not measured one. Treating them as the same requirement makes the pulse window look finished and makes a silicon counter look like the way forward. The evidence points the other way: keep the 4 ms pulse window, act on a step of about 0.3 Z, and leave the wobble alone unless the load test shows the wobble is the load.

His order for the twenty-fourth pass is still the right next measurement. The instruction test checks whether this wave is an artifact of the pulse counter. The load test checks whether a later rejector would be ignoring a real demand change. Both are worth running. Neither one, by itself, is a reason to change strategy.
