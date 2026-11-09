Job b49d0b63-b4e was preempted inside shortcut_easier_operator, then restarted
by the scheduler. An in-memory cleanup handler could not restore the 56% mask
after preemption. The restart inherited the shortcut's 10% mask, invalidating
its reference reruns. Those candidate scores were deleted and are not evidence.

Protocol version 2 journals original files and output-directory ownership to
disk before any mutation, recovers unfinished cases before running any method,
checks the original operator bytes at entry, fails if any case unexpectedly
fails, and verifies seed 7 against the provided reference before proceeding.
Completed cases resume after preemption. The empty-output shortcut was also
fixed to actually reach hidden evaluation rather than fail during generation.
