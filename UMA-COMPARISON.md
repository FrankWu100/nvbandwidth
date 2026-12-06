# Experimental RTX Spark WDDM allocation-order comparison

Base: NVIDIA nvbandwidth v1.0.0 commit `96b7eede230ed274be8ece738234d464c2a79d4b`.
This is an experimental Windows-only, single-CUDA-device mode. The original
suite and its 48 testcase IDs are unchanged. It is never run automatically.

## Build (ARM64 Developer Command Prompt)

```bat
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "LIB=%CUDA_PATH%\lib\arm64;%LIB%"
cmake -S . -B build-arm64-uma -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_CXX_FLAGS="/utf-8" -DCMAKE_CUDA_FLAGS="-Xcompiler=/utf-8"
cmake --build build-arm64-uma --parallel 4
```

First validate the ordinary suite and the new mode without pressure:

```bat
build-arm64-uma\nvbandwidth.exe --version
build-arm64-uma\nvbandwidth.exe -l
build-arm64-uma\nvbandwidth.exe -b 128 -i 3 -t 42 43 44
build-arm64-uma\nvbandwidth.exe --uma-compare uma-smoke.csv -b 128 -i 3 --uma-commit-limit 85
```

Only if the smoke test succeeds and there is sufficient memory budget, run
with an explicitly bounded pressure allocation, for example:

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-pressure-2g.csv -b 256 -i 5 --uma-pressure-mib 2048 --uma-commit-limit 85
```

No pressure is allocated by default. The default commit ceiling is 80%;
explicit values 60..85 are allowed. Buffer range 64..1024 MiB, pressure cap
0..32768 MiB. The cap is not a target that must be achieved. Pressure is
allocated with cuMemAlloc and touched in 256 MiB or smaller increments. Each
step reserves space for buffer B and verification overhead and stops if the
budget is inadequate or current-process shared usage grows by 128 MiB. The
experiment requires at least 8 GiB of system available RAM, 8 GiB of commit
headroom, 2 GiB of CUDA free capacity and an additional 256 MiB projected
margin for benchmark work. These are conservative estimates, not a guarantee:
other processes may allocate concurrently and guards are checked between
CUDA operations, not inside a kernel. Stop if the active workload is sensitive
to any slowdown. The process never unloads another model or changes OS settings.
An upstream CUDA assertion may terminate the experiment; the OS/driver should
reclaim its allocations. No new background service is installed.

## Interpretation

A and B use identical raw CUDA device allocations. They are named by allocation
order, not by proven residency. Both remain allocated for the paired tests, which
reuse upstream SM read, TMA read and SM write operations, with verification on.
The CSV includes before/after allocation and release, before/after measurements,
pressure bytes, per-process WDDM Dedicated/Shared Usage bytes, Commit, available
RAM and CUDA free bytes. The WDDM counters are matched to this process PID and
CUDA adapter LUID. Invalid or missing counters stop the experiment rather than
becoming zero. The provider is sampled outside the timed kernel.

Inspect `after_a - before_a`, `after_b - before_b`, and `after_b -
after_b_release`, and compare the paired results. A shared-dominant increment and
corresponding release are evidence consistent with shared placement; they are
not per-allocation residency proof. Other allocations may migrate between
segments, and aggregate counters can lag. Do not label A Dedicated and B Shared
when the deltas are mixed, ambiguous or do not cross the boundary. If pressure
cannot be added inside the guard, this run does not establish the difference.
A baseline and recovery help detect drift; concurrent LLM workloads can still
confound comparisons. The CSV's `cv` is the upstream coefficient of variation.
A `complete` row is required for a fully completed run; an incomplete CSV is
partial diagnostic data only. The program refuses to overwrite a readable
existing CSV. The ordinary JSON output format is not used for this mode.

NVIDIA background: https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html

v1 and v2.1 have been compiled and exercised on RTX Spark N1X / Windows ARM64 (CUDA 13.5, driver 621.40).
Copy and pointer-chase/page-stride latency are intentionally deferred until the
allocation/telemetry experiment is validated.

## v2: direct allocation paths (no pressure)

`--uma-direct` adds a second mode; omit it to retain the v1 allocation-order
spillover experiment. No new pressure is allocated in direct mode. Three
same-sized buffers coexist in the same primary CUDA context:

| CSV allocation name | API | Intended memory path |
| --- | --- | --- |
| device | cuMemAlloc | GPU-exclusive; Dedicated preferred, actual placement inferred from counters |
| shared_cached | VirtualAlloc2 (2 MiB alignment) + cuMemHostRegister + cuMemHostGetDevicePointer | CPU/GPU coherent, L2-cacheable on RTX Spark according to NVIDIA |
| shared_uncached | cuMemHostAlloc + cuMemHostGetDevicePointer | CPU/GPU coherent, non-L2-cacheable on RTX Spark according to NVIDIA |

These paths test direct GPU reads/writes to their mapped addresses; there is no
CPU/GPU transfer in the timed operation. Device pattern initialization retains
upstream code; mapped host pattern initialization uses CPU stores outside the
measurement. Verification reuses upstream code. The API cache policy does not
prove actual cache hit rates or per-allocation WDDM residency. The Shared CPU/GPU
coherent paths are not equivalent to a GPU-exclusive device allocation that has
spilled over into Shared.

Build the incremental v2 patch on top of v1, then run:

```bat
cmake --build build-arm64-uma --parallel 4
build-arm64-uma\nvbandwidth.exe --uma-compare uma-direct-128.csv --uma-direct -b 128 -i 3 --uma-commit-limit 85
```

After successful SM read/write verification, optionally test TMA:

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-direct-tma-128.csv --uma-direct --uma-direct-tma -b 128 -i 5 --uma-commit-limit 85
```

Use an even MiB size (64..1024); host registration uses 2 MiB-aligned virtual
address and size, not a guarantee of 2 MiB physical pages. Try 256 or 512 MiB
only if guards allow. All requested paths are warmed at 64 MiB before the
allocation snapshots. For each metric, forward and reverse order yields two
measurements per type (A B C C B A). Each reports median and CV over `-i`
upstream samples. Compare both rounds; do not use warmup rows as results.
CSV phase names `before_alloc_*`, `after_alloc_*`, `before_release_*`,
`after_release_*` retain evidence for placement. `complete` is required.
Direct mode rejects nonzero pressure. The v1 guards remain, plus a full-size
staging allowance and a projected 1280 MiB TMA first-use margin. Actual driver
resource use can exceed estimates; upstream CUDA assertions may terminate.
Use a fresh CSV path each run. SM read/write are the first smoke test; TMA
mapped-pointer support must be verified separately. v2.1 direct SM read/write and TMA read have been exercised on N1X at 64–256 MiB; the 512 MiB run was incomplete. Do not equate these host-backed paths with GPU-exclusive spillover.


## v2.2: GPU-exclusive spillover evidence

The allocation-order path now prioritizes a valid comparison, not filling
memory. Omit --uma-direct. Target buffers and filler use cuMemAlloc and GPU
touch; no host registration substitutes for spillover. Prime all operations
before recording placement snapshots.

- A must have a dedicated-dominant allocation increment; B must have a
  shared-dominant increment. Dominance means the expected increment is within
  10% of the buffer size and the absolute change in the other segment is at
  most 10% of the size. Mixed or unknown deltas are not valid comparisons.
- Pressure uses bounded 256 MiB or smaller chunks. Stop at >=128 MiB process
  shared growth, a guard or the cap. Reserve B AND full read staging space.
- If evidence passes, measure ABBA for each metric under the same pressure.
  Check process counters before and after each operation against paired anchor.
- Check B release while filler remains, then A release after recovery.
  A complete row means aggregate deltas and paired snapshots agree, not
  proof of individual pointer residency or absence of hidden migrations.
- Exit 2: spillover_not_observed or spillover_inconclusive. Exit 1: error.
  Exit 0: complete. Partial CSV is diagnostic, not a validated pair.
- New CSV columns: optional WDDM adapter-wide memory, NVML GPU utilization,
  SM clock and power (mW). Blank means unavailable; snapshots are outside the
  timed operation, not interval averages. Recoverable errors get a CSV row.
  Fatal upstream assertions may bypass it.
- Keep the existing conservative measurement guard, 85% maximum commit ceiling,
  8 GiB physical/commit reserves, 2 GiB CUDA reserve and 32 GiB pressure cap.
  No OS/page-file settings are changed.

ARM64 Developer CMD, start with a small buffer and bounded pressure:

~~~bat
cmake --build build-arm64-uma --parallel 4
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-128-8g.csv -b 128 -i 5 --uma-pressure-mib 8192 --uma-commit-limit 85
~~~

Do not raise the commit ceiling to force a result. If the guard prevents
crossing the boundary, preserve the CSV. Try a safe naturally higher dedicated
load or a planned, separately authorized idle-machine experiment. No existing
model is closed; active workloads may suffer contention. V2.2 compiled and ran on RTX Spark N1X; an 8 GiB pressure test correctly reported no spillover. Random access/page-stride latency is deferred.
NVIDIA documents non-configurable placement and smaller shared pages:
https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html


## v2.3: adaptive pressure, explicit 64 GiB cap

The default pressure remains zero. The maximum explicit --uma-pressure-mib
is now 65536 (64 GiB); it is not an allocation target. Existing guards,
including the 85% maximum commit ceiling, 8 GiB physical/commit reserves,
2 GiB CUDA reserve, and staging allowance, are unchanged.

The pressure_plan CSV row records the initial commit, physical-snapshot
and CUDA budgets, and the NVML reported memory total / estimated gap
when available. NVML total is a heuristic for step selection on RTX Spark
WDDM, not a guarantee of the dedicated allocation boundary. The physical
snapshot budget is not a cumulative pressure limit: dedicated allocations
may leave CPU-visible available RAM nearly unchanged. All guards are
re-evaluated before each chunk. Step sizes are 1024 MiB when more than 8 GiB
from the estimated boundary, 256 MiB within 8 GiB, and 64 MiB within 2 GiB.
If capacity or adapter accounting is unavailable, use 256 MiB. If the guard
rejects a larger step, retry the budget check with a smaller step, never
with a higher ceiling. Stop on observed shared growth, guard, allocation
failure, or explicit cap; A/B evidence requirements are unchanged.

Example for a controlled test after checking actual system headroom:

```bat
cmake --build build-arm64-uma --parallel 4
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-v23-128-64g.csv -b 128 -i 5 --uma-pressure-mib 65536 --uma-commit-limit 85
```

No OS/page-file changes, process shutdown or reboot are performed by the
benchmark. An operator may separately adjust the page file if appropriate,
verify the actual Commit Limit, and restart only at a planned time if required.
A larger page file is not additional GPU RAM. Page file usage telemetry beyond
system commit accounting is deferred. V2.3 requires Windows ARM64 build and
physical-device validation. Avoid high-pressure tests during important work.


## v2.4: system-managed pagefile growth and paging telemetry

Windows pagefile policy is left untouched. Confirm system-managed paging and
adequate disk space before running the explicitly opted-in growth experiment.
The ordinary commit ceiling remains 60–85%. The growth flag requires nonzero
CUDA pressure and --uma-commit-limit 85; it is incompatible with direct mode.
During pressure only, it allows up to 92% projected commit, retains the 8 GiB
commit and available-RAM reserves and the 2 GiB CUDA reserve, and shrinks chunks
to 64 MiB from 88% commit onward. Above 90%, stop allocating and poll for Windows
to increase Commit Limit (at most 20 seconds per wait, two waits maximum).
If growth is absent or insufficient, a guard rejects pressure, or CUDA fails,
stop adding pressure; release on timeout and do not force a pagefile change.
The B allocation and every timed measurement retain the ordinary 85% ceiling.
The explicit 64 GiB pressure cap is unchanged. No CPU stressor or arbitrary
host-memory filler is used. The test can still cause system stalls, application
allocation failures or paging; do not run during important work. No guarantee
that Windows will grow the pagefile or that any GPU allocation is resident.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-v24-grow.csv -b 128 -i 5 --uma-pressure-mib 65536 --uma-commit-limit 85 --uma-grow-pagefile
```

Every UMA experiment also writes PATH.paging.csv at approximately one-second
intervals, independently of CUDA timing. The main CSV gains unix_ms for joining
both files. The companion CSV records system commit, commit limit, available
RAM, total pagefile size and used bytes (EnumPageFilesW), PDH page input/output
and read/write rates, modified-page bytes, pagefile usage, disk read/write rates
and CPU utilization. Unavailable measurements are blank, not zero; rate counters
may lack a first sample. The sampling thread is joined at scope exit. CUDA
allocation/release evidence remains mandatory. An observed commit limit increase
alone is not proof of pagefile growth: check the actual pagefile size column.
Paging counters and disk rates are system-wide and include file-backed activity;
they cannot identify pagefile.sys-specific I/O or attribute GPU bandwidth changes
without further controlled tests. CPU DRAM load and deliberately forced paging
are separate future experiments. Windows ARM64 compilation and hardware testing
remain pending.


## v2.4.1: hysteresis after a transient 90% crossing

In the initial v2.4 physical-device run, CUDA pressure reached 47936 MiB,
commit briefly reached 90.0129%, then fell below 90% during the wait.
Commit Limit and pagefile size/usage remained unchanged; page-output and
page-write rates were zero throughout the available sampled intervals.
There was no GPU-exclusive shared allocation in that run. This does not
prove the OS would never expand the file, or establish paging-related GPU
performance loss.

The explicitly opted-in growth mode now aims for 91% before waiting, with
90.5% as the resume threshold. A drop below 90.5% without limit growth
resumes bounded allocation if another wait attempt remains. Wait at most
30 seconds per attempt, at most two attempts total. The existing projected
92% ceiling, 8 GiB commit/physical reserves, 2 GiB CUDA reserve, 64 GiB
pressure cap, and 85% ceiling for actual bandwidth measurements are retained.
No pagefile settings or CPU memory filler are used. If growth is insufficient,
the guards reject allocation, or the attempt budget is exhausted, stop.
Growth is not guaranteed, and the operator should save important work before
this high-pressure experiment. Windows ARM64 build and runtime validation
of v2.4.1 are pending.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-v241-grow.csv -b 128 -i 5 --uma-pressure-mib 65536 --uma-commit-limit 85 --uma-grow-pagefile
```


## v2.4.2: independent growth stage and preflight diagnostics

The previous experiment saw an external adapter-accounting jump of about 14.4
GiB beyond its own 1 GiB allocation; the commit guard stopped the run. A later
snapshot returned to 61.24% commit, with 163.72 GiB limit and the same 102186 MiB
pagefile. No automatic growth has yet been established.

With --uma-grow-pagefile, collect a preflight snapshot before timed warm-up.
If the ordinary commit budget does not cover estimated need (including warm-up
and staging), independently attempt bounded pagefile growth using CUDA device
allocations. No benchmark kernels except allocation touch; no CPU memory filler.
Keep the same 91% target, 90.5% resume threshold, 92% projected ceiling,
absolute 8 GiB commit/physical and 2 GiB CUDA reserves, 64 GiB explicit cap,
30-second wait and two-attempt cap. Use at most 256 MiB allocation increments
in growth stage, 64 MiB from 88% commit onward. Actual pagefile size AND commit
limit must increase relative to the initial snapshot. Release the temporary
allocations before warm-up; if growth is unconfirmed, return 2 without another
pressure cycle. If the ordinary budget is initially sufficient, skip growth.
All stage-2 pressure and bandwidth operations stay at the normal ceiling.
This is a heuristic preflight, not a guarantee that spillover will be observed.

Guards now include observed commit, limit, available RAM, CUDA free, requested
bytes and signed commit-ceiling margin. Adapter-wide minus process accounting
jumps of at least 2 GiB between observed snapshots stop pressure as interference;
this is not per-process attribution and can miss smaller or between-sample
changes. Other processes can still cross a guard asynchronously. No OS settings
or unrelated processes are modified. No further ceiling escalation if Windows
does not grow the file. Save important work before starting a pressure run.

If either requested CSV or its paging companion exists, select a new pair with
Unix-millisecond timestamp and PID suffix; print both output paths. This is a
best-effort collision check, not a multiprocess exclusive file reservation.
The existing filenames are retained. V2.4.2 is pending Windows ARM64 build
and physical-device validation.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-v242-grow.csv -b 128 -i 5 --uma-pressure-mib 65536 --uma-commit-limit 85 --uma-grow-pagefile
```


## v2.4.3: separate growth, allocation evidence, and bandwidth outcomes

The v2.4.2 hardware run (PID 58108, N1X, 2026-12-06) observed the first
shared-dominant 64 MiB device allocation at pressure 18688 MiB, following
18624 MiB of dedicated-dominant pressure. Process shared usage increased
by 64 MiB while dedicated increased by about 0.125 MiB; this pattern
continued across 36 allocations for a net 2304 MiB of shared growth.
The adapter dedicated counter plateaued around 61 GiB, below the nominal
64000 MiB capacity. Releasing filler returned the process segment counters
to the initial baseline. Aggregate counter evidence is strong but is not
individual pointer-residency proof. Actual pagefile capacity remained
102186 MiB; commit reached ~91.08%, stayed above 90.8% for ~31 seconds,
and timed out. All 177 valid page-output/write rate samples were zero;
pagefile usage fell, not rose. File-backed reads and unrelated disk traffic
were present. GPU utilization during the waiting stage remained high due
to an unisolated workload; no formal bandwidth result was obtained.

The growth stage now records a fresh before-allocation snapshot, classifies
shared-dominant chunks using the existing 10% delta tolerance, tracks the
first such allocation and consecutive streak, and checks shared release
against accumulated shared-dominant bytes and the initial shared baseline.
Two or more consecutive shared-dominant increments plus consistent release
produce growth_spillover_observed; weaker evidence is recorded separately.
If pagefile growth is unconfirmed, stage 2 remains blocked and the terminal
status distinguishes observed spillover from missing bandwidth data. Exit 2
still indicates incomplete formal benchmark. The 85% normal ceiling, 92%
opt-in growth ceiling, absolute reserves, allocation cap and wait cap are
unchanged. No manual pagefile change, automatic ceiling escalation, CPU
filler or timed GPU test above the normal guard is introduced. The Windows
ARM64 build and physical-device validation of this change remain pending.


## v2.5: explicit high-commit spillover diagnostic

The v2.4.2 run crossed the dedicated/shared boundary at about 89.67% commit.
The 85% normal ceiling prevented collecting paired bandwidth measurements even
though the allocation path was observed. This revision allows explicitly
choosing --uma-commit-limit 86..92 only for nonzero device-spillover pressure
without --uma-direct or --uma-grow-pagefile. The ordinary default remains 80,
normal recommended ceiling 85. The separate pagefile-growth workflow continues
to require 85 and uses its existing temporary 92% growth ceiling.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-v25-92.csv -b 128 -i 5 --uma-pressure-mib 65536 --uma-commit-limit 92
```

Do not add --uma-grow-pagefile for this diagnostic. A pagefile expansion is
not required. Existing A/B allocation and release checks, ABBA order, paging
telemetry and 64 GiB explicit pressure cap remain. Absolute free commit and
physical RAM reserves remain 8 GiB each, CUDA free reserve 2 GiB; the most
restrictive guard wins. The diagnostic slows pressure increments to at most
256 MiB from 80% commit and 64 MiB from 88% commit. Add a pre-allocation
accounting snapshot and recheck the budget before each pressure chunk. Stop
on a large positive external accounting jump; paired measurements also check
process and external-accounting drift before and after operations. Aggregate
counters do not prove pointer residency or rule out all background activity.

The diagnostic records the selected ceiling and distinguishes high-commit
runs in the main CSV. Do not pool these with idle measurements without checking
paging, GPU utilization, clocks, and other load. A projected 92% ceiling is
not a guarantee that another process cannot exceed it between samples. High
memory pressure may disrupt other applications or stall the system. Save work
first, do not run during important work, and do not increase the ceiling if the
benchmark stops. No pagefile/OS settings are changed, no processes are closed.
No claim of a successful bandwidth measurement until hardware validation.
Seven compile-time assertions cover the new ceiling policy; Windows ARM64
build and execution are pending.


## v2.6: read-only startup gate with bounded automatic resume

The v2.5 hardware run was blocked before the first benchmark buffer: commit
162.18 GiB / 167.82 GiB (96.64%), less than the 8 GiB absolute commit reserve.
A later operator snapshot confirmed that the system-managed pagefile grew
from 102186 to 106383 MiB (+4197 MiB), while its used space decreased. The
exact event responsible for growth is unknown; expansion is not page-out.

UMA now enters a Windows-only startup gate before the upstream explicit
cudaMalloc sanity check and kernel preload. Driver/device enumeration and
NVML initialization still occur in main, so this does not promise zero
internal driver overhead. The ordinary suite retains its existing startup.
For explicit high-commit diagnostics (86..92%) and --uma-grow-pagefile, wait
up to 180 seconds, polling about once per second. Require three consecutive
passing Windows snapshots, including projected warm-up/staging budget and
8 GiB physical/commit reserves (growth mode reserves its own small startup
budget). Ordinary UMA runs perform a single check, not a wait. The CUDA free
reserve is checked after kernel preload/context creation, before scratch
allocation. If a guard fails during initialization or active measurement,
abort and release rather than retrying with live pressure buffers.

The main CSV records startup_waiting, startup_ready, startup_wait_timeout
or startup_guard_blocked with host memory, actual pagefile size and changes,
and optional adapter-wide WDDM counters. PID segments and CUDA free are blank
before benchmark allocation, not zero. The separate paging CSV records a
synchronous initial snapshot before its worker starts, including for immediate
startup rejection; first rate counters may be blank. Both files share wall-clock
unix_ms; main elapsed_ms includes startup wait. If the pagefile and Commit
Limit both grow relative to startup, log the observed increase, without
attributing the cause. Existing output-name collision behavior remains.

No higher ceiling, OS setting changes, CPU filler, model shutdown, or forced
pagefile resize. A run cannot force growth while waiting; it only observes
natural expansion or falling commit. If neither makes enough room before the
bounded timeout, return 2 without benchmark allocations. External processes
can still change memory after a passing sample. High pressure remains risky.
Build and Windows ARM64 hardware validation are pending.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-spillover-v26-92.csv -b 128 -i 5 --uma-pressure-mib 65536 --uma-commit-limit 92
```


## v2.7: CPU/GPU bandwidth contention, independent of spillover pressure

Run CPU-copy contention without allocating GPU filler or intentionally
inducing paging. Explicit --uma-cpu-contention accepts 1..8 workers; it
requires --uma-compare, zero pressure, no direct/growth mode, and commit
ceiling <=85. Existing v2.6 spillover and growth workflows are unchanged.
Each worker has two touched 64 MiB ordinary host buffers, kept allocated
through idle and loaded rounds, for 128 MiB/worker (1 GiB maximum). Workers
copy sequential 4 MiB chunks and reverse source/destination on full passes;
no affinity, priorities, process shutdowns or OS memory setting changes.
Normal OS scheduling and cache behavior apply. The guard includes the CPU
buffer footprint before startup and allocation; physical and commit
reserves remain 8 GiB, CUDA reserve 2 GiB. Abort on guard or accounting drift.

One GPU device allocation is classified from process WDDM deltas as
DedicatedDominant or SharedDominant; reject mixed/unknown. No filler is
used to force either placement. Warm GPU SM read, TMA read, SM write first.
For each metric measure idle / copy / copy / idle using the same buffer.
Worker start waits until every worker has completed an initial full pass;
workers run during the upstream doMemcpy call and are joined afterwards,
including on exceptions. Record logical copy bytes (read plus write), copy
payload GB/s (half logical traffic), and wall seconds over that call, not
GPU event duration or measured physical DRAM traffic. CPU rates include
GPU setup/verification inside doMemcpy and have 4 MiB chunk granularity.
A/B GPU timing is the existing verified upstream benchmark; CPU traffic
may not coincide uniformly with every timed kernel. No CPU-only baseline,
read-only/write-only CPU workload, forced paging, pointer residency proof,
or completed hardware bandwidth result is claimed here. Idle means no
added test workers, not an otherwise idle system. Compare identical GPU
allocation classifications and inspect background paging/GPU utilization.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-cpu-copy-1.csv -b 256 -i 5 --uma-cpu-contention 1 --uma-commit-limit 85
build-arm64-uma\nvbandwidth.exe --uma-compare uma-cpu-copy-4.csv -b 256 -i 5 --uma-cpu-contention 4 --uma-commit-limit 85
build-arm64-uma\nvbandwidth.exe --uma-compare uma-cpu-copy-8.csv -b 256 -i 5 --uma-cpu-contention 8 --uma-commit-limit 85
```

Windows ARM64 compile and hardware measurements remain pending. At the
v2.6 observed 98–99% system commit, the test must refuse to allocate;
this mode does not bypass the guard or solve that system condition.


## v2.8: small live SM bandwidth probe

When two real models already occupy the dedicated and shared segments,
use an explicit small probe instead of allocating filler or waiting for
85/92% system commit. The user's live screenshot showed ~104.4 GiB GPU
usage, a second model with 38.75 GiB shared and 0.45 GiB dedicated, and
~177/178 GB commit. Do not infer SSD paging from disk activity alone.

```bat
build-arm64-uma\nvbandwidth.exe --uma-compare uma-live-64.csv -b 64 -i 5 --uma-live-probe
````

The live probe uses one 64..256 MiB device allocation and a 2 MiB scratch (including first-use kernel warm-up),
plus CUDA context/kernel overhead. It skips full upstream kernel preload
and full-size pinned verification staging. Its independent absolute guards
require projected 512 MiB free commit, 1 GiB available physical RAM and
(after context creation) 256 MiB CUDA free, plus 256 MiB estimated init
allowance before operations. No percentage threshold or filler. These are
not guarantees of safe allocation: driver first-use cost and concurrent
applications can exceed estimates. Save work before using. If the absolute
guard fails, do not bypass it; no OS setting change or model unloading.

GPU-event medians from separate simple vector SM read/write kernels, with
small checksum readback, in read/write/write/read order. WDDM before/after
allocation and release deltas classify placement, aggregate accounting only.
Mixed or drifting results are retained but not labeled as a validated segment
comparison. This is not the upstream SM/TMA benchmark or an isolated test;
compare only identical live-probe size and workload. 64 MiB can include cache
effects. Use 128/256 MiB if sufficient headroom. Background GPU utilization
and paging remain recorded. No TMA, CPU copy, or controlled paging in this
mode. No automatic retries or stress allocations. Existing modes unchanged.
Windows ARM64 build and actual performance validation are pending.


## v2.9: collect all paired metrics despite aggregate segment drift

The 256 MiB v2.8 paired run reached shared-dominant B at 56960 MiB filler,
then measured A SM read 269.887 and B SM read 268.940 GB/s. Before the
second B measurement, dedicated rose about 64 MiB and shared fell 64 MiB.
The original 10% segment stability tolerance rejected this drift and stopped
the entire ABBA loop, so TMA read and SM write were not measured under pressure.
B release still showed shared-dominant and A release dedicated-dominant;
the moving allocation cannot be identified from these aggregate counters.

The new order is SM read A/B, TMA read A/B, SM write A/B, then SM write B/A,
TMA read B/A, SM read B/A. Each metric still has ABBA order, with other
metrics interleaved between the two pairs. The original anchor and 10%
tolerance remain unchanged. Segment-accounting drift alone no longer stops
collection; affected and subsequent samples are explicitly provisional,
even if counters later return to the old anchor. pair_sample_status and
pair_metric_status distinguish diagnostic data from anchor-consistent data.
Even anchor-consistent samples require final allocation/release validation;
any drift leaves final status spillover_inconclusive, exit 2. A large
external GPU accounting jump, capacity guard, verification or CUDA error
still aborts. No pointer residency proof or relaxation of memory guards.

Run the same command as v2.8 paired mode. All three metrics should be
collected if actual safety and operation checks pass. Windows ARM64 build
and hardware verification remain pending.


## v2.10: adaptive shared cushion and independent metric retries

The prior run stopped after only 128 MiB of shared filler, then observed a
64 MiB segment-accounting transfer. Instead aim for 2048 MiB of extra
process Shared above the pre-filler anchor (B absent), with a 1024 MiB
low-water mark. Once 128 MiB of spillover is observed, use up to 512 MiB
chunks, falling back to 256/64 MiB when the projected budget requires it.
The target is best effort, never a reason to bypass the user pressure cap,
commit ceiling or 8 GiB commit/physical and 2 GiB CUDA reserves. No manual
pagefile change. Allocation errors and large external jumps abort.

For SM read, TMA read and SM write independently, allocate B after checking
cushion, classify its allocation, run ABBA on the same A and B, and classify
B release. If accounting drifts, retry only that metric with a freshly
verified B (up to two retries). Refill to target if the cushion falls below
1 GiB, or add a further 512 MiB target if B allocation/release is not shared.
Do not allocate extra filler while B is held. All added filler counts toward
the original total cap. If capacity prevents reaching target, still attempt
B if its measurement budget passes. Last attempt retains drifted bandwidth
as provisional; do not average it into accepted attempts. A remains allocated
across metrics; its final release is still required for overall completion.

CSV: shared_cushion_status, pair_attempt_preflight, pair_attempt_status and
pair_metric_status identify independent attempts and their validity. Select
only the accepted attempt per metric (pending final A release), not all rows
with matching phase names. A final spillover_inconclusive does not erase
previously collected measurements, but final A validation must be considered.
Aggregate process counters cannot prove pointer residency, identify migrated
filler, or exclude all changes between samples. The cushion refers to observed
aggregate shared growth, not a guarantee of physical resident pages. Windows
ARM64 build and hardware validation remain pending.


## v2.11: prioritize measurement budget over shared cushion

The v2.10 hardware run reached 57984 MiB filler and 1536 MiB aggregate
extra Shared, then all three B allocations were blocked by a projected
commit gap of approximately 31–82 MiB. The fixed 768 MiB measurement
reservation was consumed by small background fluctuations. Baseline and
recovery succeeded; no paired bandwidth was measured in that run.

Filler planning now reserves an additional best-effort 512 MiB on top
of the existing 2*buffer + 256 MiB measurement allowance. Before each
metric attempt, check the budget and, when needed, release recent filler
chunks (at most 32 chunks / 2 GiB per attempt) with B absent. Prefer the
extra headroom, but preserve remaining spillover when the hard measurement
budget passes. Record pressure_trim_before/after and pair_budget_status.
Revalidate B after trimming, never infer its placement from cushion alone.
Check again before B allocation and before every timed operation; if the
projected staging budget is lost while B is held, release B and retry the
metric, subject to the existing attempt cap. CUDA errors and hard guard
failures inside operations still abort. The selected percentage, absolute
reserves, simultaneous pressure cap, 2 GiB cushion target and 1 GiB refill
threshold are unchanged. Filler may fall below target to prioritize actual
measurements. Aggregate accounting cannot prove individual residency.
Windows ARM64 build and hardware validation are pending.
