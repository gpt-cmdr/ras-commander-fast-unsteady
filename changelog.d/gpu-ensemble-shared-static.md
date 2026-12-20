### Multi-storm GPU ensembles: shared static arrays and a parallel hierarchy rebuild

- Concurrent `solve-ensemble` storms on the VRAM-resident backend hold one device copy of their
  equal mesh, property-table and fine-level matrix index arrays. Matrix values, state and the
  coarse solver levels stay separate. The ensemble summary reports the shared bytes as
  `gpu_shared_static`.
- A storm that does not fit in the free device memory waits for a running one to finish; it
  failed before.
- The host part of a GPU solver hierarchy rebuild runs on several threads and reuses its device
  and host buffers. The hierarchy does not depend on the number of threads.
  `FAST_UNSTEADY_GPU_AMG_HOST_THREADS` (1 to 64) sets the count, and a value that cannot be used
  is refused; `FAST_UNSTEADY_GPU_REBUILD_STATS` prints the time of each rebuild stage.
- The local solves of a step pass their GPU buffers and stream on to the next one instead of
  creating and freeing them each time.
