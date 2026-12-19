### VRAM-resident diffusion wave: outlet-free same-mesh connections (fixed step)

`--solver gpu-amg-vram` now runs fixed-step plans whose only connections are same-mesh
connections without a gate, culvert or weir equation. Their overflow crosses the connection
faces through the installed crest tables, so every cell stays resident on the device. The host
receives a small per-step gather of the connection cells and faces (new plugin exports
`fu_gpu_dw_set_watch` / `fu_gpu_dw_read_watch`), from which it writes the connection rows,
runs the crest-read stop and keeps the crest cap-row tally. The device step follows the native
iteration-cap rules (`fu_gpu_dw_set_iteration_cap`), which the dispatcher turns on by default
for these plans. The start runs the combined connection warm-up, rain included, as the host does.
Gated, culverted or equation connections, an area warm-up followed by a combined warm-up, and
same-mesh connections on the Courant clock are still refused under
`solver.vram_resident_unavailable`. A plugin without the new exports refuses these plans.
