### Multi-storm ensembles: one host copy of the plan and several GPUs

- The storms of one `solve-ensemble` open and decode the plan once and share its mesh, property
  tables, gradient stencils, upload arrays, rain and loss inputs and copied input datasets in host
  memory. Forcing, state and outputs stay separate, and every storm's result is the result of the
  same storm run alone. The summary reports the sharing as `host_shared`.
- Storms that run at once on the VRAM-resident backend are spread over every visible CUDA device,
  or over those named with `solve-ensemble --gpu-devices auto|N1,N2,...`. Each device has its own
  shared static arrays and its own memory gate. A storm goes to the device with the fewest storms
  that has room for it, and waits while it fits on none. The summary reports the device of each
  storm and the totals of each device as `gpu_devices`.
- Every storm of a `sequential` ensemble runs on a thread of its own.
- A result file is written to disk as it is encoded instead of being built in memory first, and
  `solve` reads the plan file once instead of twice.
