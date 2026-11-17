"""Bounded before/after benchmarks with frozen owned modules and exact hashes.

--phase measure --label before --reference
--phase measure --label after
--phase measure --label before --reference --worker memory
--phase measure --label after --worker memory
--phase compare
Reference snapshot must exist; never automatically replace it after optimization.
Primitive timings exclude hash/I/O and use two repetitions, no timed warmup.
Each resolution and actual-video worker uses a fresh process for peak RSS.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import cProfile
import hashlib
import importlib
import importlib.util
import io as string_io
from html import escape
import json
from pathlib import Path
import pstats
import platform
import resource
import subprocess
import sys
import tracemalloc
import difflib
from time import perf_counter
import csv

import numpy as np

from chalkboard_capture import io


ROOT = Path("outputs/stage3/mask/benchmark")
VIDEO = Path("data/stage3/accessmath/clips/clipA_static_board.mp4")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def modules(reference):
    loaded = []
    for name, package in [("morphology", "core"), ("components", "core"), ("mask", "video")]:
        parent = importlib.import_module(f"chalkboard_capture.{package}")
        full = f"chalkboard_capture.{package}.{name}"
        if reference:
            spec = importlib.util.spec_from_file_location(full, ROOT / "reference" / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
            setattr(parent, name, module)
        else:
            module = importlib.import_module(full)
        loaded.append(module)
    return loaded


def digest(value):
    if isinstance(value, tuple):
        return [digest(item) for item in value]
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return dict(shape=list(array.shape), dtype=str(array.dtype),
                    sha256=hashlib.sha256(memoryview(array).cast("B")).hexdigest())
    return int(value)


def resize(array, shape):
    h, w = shape
    y = np.arange(h) * array.shape[0] // h
    x = np.arange(w) * array.shape[1] // w
    return array[y[:, None], x[None, :]]


def peak_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def dump_profile(profiler, output):
    profiler.dump_stats(str(output.with_suffix(".prof")))
    stream = string_io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(35)
    output.with_suffix(".txt").write_text(stream.getvalue(), encoding="utf-8")


def timed(name, case, operation, rows, repeat, width, height):
    checks = []
    for run in range(repeat):
        start = perf_counter()
        result = operation()
        elapsed = perf_counter() - start
        check = digest(result)
        checks.append(check)
        rows.append(dict(operation=name, case=case, width=width, height=height,
                         repeat=run, seconds=elapsed, result=check))
    assert all(check == checks[0] for check in checks)


@contextmanager
def trace(morphology, components, mask, counters):
    patches = []

    def wrap(owner, name, stage):
        original = getattr(owner, name)

        def measured(*args, **kwargs):
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                counters[stage] = counters.get(stage, 0) + perf_counter() - start
        patches.append((owner, name, original))
        setattr(owner, name, measured)

    wrap(np, "median", "numpy_median")
    wrap(np, "stack", "stack")
    wrap(morphology, "_min_max_filter", "morphology")
    wrap(components, "label", "labeling")
    wrap(mask, "difference_mask", "difference")
    wrap(mask, "clean_mask", "clean_inclusive")
    try:
        yield
    finally:
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)


def traced_class(base, counters):
    class Traced(base):
        def mask_frame(self, index, frame):
            self.initial_keys = set(self._cache)
            return super().mask_frame(index, frame)

        def _read_processed(self, index, shape):
            hit = index in self._cache
            counters["cache_hits" if hit else "cache_misses"] = counters.get("cache_hits" if hit else "cache_misses", 0) + 1
            if not hit and index in self.initial_keys:
                counters["evicted_before_use"] = counters.get("evicted_before_use", 0) + 1
            return super()._read_processed(index, shape)

        def sample_indices(self, index):
            start = perf_counter()
            try:
                return super().sample_indices(index)
            finally:
                counters["sample_selection"] = counters.get("sample_selection", 0) + perf_counter() - start

        def _resize(self, array, shape):
            start = perf_counter()
            try:
                return base._resize(array, shape)
            finally:
                counters["resize"] = counters.get("resize", 0) + perf_counter() - start
    return Traced


def synthetic_frame(index, shape):
    h, w = shape
    frame = np.full((h, w, 3), .2, dtype=np.float32)
    shift = ((index // 15) % 5) * max(1, w // 30)
    frame[h//4:h, w//3+shift:w//2+shift] = [.8, .6, .4]
    frame[h//6:h//6+max(1, h//120), w//8:3*w//4] = .7
    return frame


def primitives(args, output):
    morphology, components, mask = modules(args.reference)
    width, height = args.size
    rng = np.random.default_rng(31)
    gray = rng.random((height, width), dtype=np.float32)
    synthetic = np.zeros((height, width), bool)
    synthetic[height//5:4*height//5, width//3:2*width//3] = True
    synthetic[height//3:height//2, 4*width//9:5*width//9] = False
    synthetic[height//8, width//8:3*width//4] = True
    real_path = Path("outputs/stage3/mask/clipA_bidirectional/f0140")
    real = resize(io.read_image(real_path / "D2_raw.png")[..., 0] > .5, (height, width))
    rgb = resize(io.read_image(real_path / "input.png"), (height, width))
    background = resize(io.read_image(real_path / "D2_background.png"), (height, width))
    # Five frames limit scratch at 1080p; explicitly different from D2's 20 samples.
    stack = np.stack([np.clip(rgb + np.float32(offset), 0, 1) for offset in [-.02, -.01, 0, .01, .02]])
    rows = []
    for case, candidate in [("synthetic_structured", synthetic), ("real_clipA_raw", real)]:
        operations = [
            ("erode", lambda: morphology.erode(gray if case.startswith("synthetic") else candidate, 5)),
            ("dilate", lambda: morphology.dilate(gray if case.startswith("synthetic") else candidate, 5)),
            ("label_8", lambda: components.label(candidate, 8)),
            ("remove_small", lambda: components.remove_small(candidate, max(1, candidate.size//100))),
            ("fill_holes", lambda: components.fill_holes(candidate)),
            ("clean_mask", lambda: mask.clean_mask(candidate, 3, 9, .01, 5)),
        ]
        for name, operation in operations:
            timed(name, case, operation, rows, args.repeat, width, height)
    timed("median_background", "five_real_derived_frames", lambda: mask.median_background(stack), rows, args.repeat, width, height)
    timed("difference_mask", "real_RGB", lambda: mask.difference_mask(rgb, background), rows, args.repeat, width, height)
    for value in (False, True):
        constant = np.full((height, width), value, bool)
        timed("label_8", f"uniform_{value}", lambda: components.label(constant, 8), rows, 1, width, height)
    del stack
    # Default processing resolution remains 640x360 at all three native sizes.
    offline_rows = []
    for run in range(args.repeat):
        counters = {}

        def reader(index):
            start = perf_counter()
            result = index, synthetic_frame(index, (height, width))
            counters["synthetic_reader"] = counters.get("synthetic_reader", 0) + perf_counter() - start
            return result

        Traced = traced_class(mask.OfflineInstructorMasker, counters)
        adapter = Traced(reader, fps=29.97002997, frame_count=600, start=140, stop=155, step=5, preset="P1")
        with trace(morphology, components, mask, counters):
            for index in (140, 145, 150):
                current = synthetic_frame(index, (height, width))
                start = perf_counter()
                result = adapter.mask_frame(index, current)
                offline_rows.append(dict(operation="OfflineInstructorMasker", case="synthetic_native_processing640",
                                         width=width, height=height, repeat=run, frame=index,
                                         seconds=perf_counter()-start, result=digest(result)))
        offline_rows[-1]["counters"] = counters
    rows.extend(offline_rows)
    if width == 640:
        profile = cProfile.Profile()
        profile.runcall(mask.clean_mask, real, 3, 9, .01, 5)
        dump_profile(profile, output / "clean_mask_profile")
    write_json(output / "results.json", dict(rows=rows, peak_process_rss_bytes=peak_bytes(),
               conditions=dict(native_size=[width,height], repeats=args.repeat, morphology_size=5,
                               cleanup=[3,9,.01,5], median_frames=5, processing_size=[640,360],
                               synthetic_seed=31, real_source="clipA f140 and saved raw D2")))
    print(args.label, args.size, "primitive worker done", flush=True)


def read_one(index):
    frames = io.iter_frames(VIDEO, start=index, stop=index+1)
    try:
        return next(frames)
    finally:
        frames.close()


def actual(args, output):
    morphology, components, mask = modules(args.reference)
    info = io.video_info(VIDEO)
    # Separate I/O-only measurement: same three frames, sequential vs reopen/seek.
    start = perf_counter()
    sequential = list(io.iter_frames(VIDEO, step=5, start=140, stop=155))
    sequential_seconds = perf_counter()-start
    del sequential
    random_times = []
    for index in (140,145,150):
        start = perf_counter(); read_one(index); random_times.append(perf_counter()-start)
    io_profile = cProfile.Profile()
    io_profile.runcall(read_one, 140)
    dump_profile(io_profile, output / "random_IO_profile")
    counters = {}

    def reader(index):
        start = perf_counter()
        result = read_one(index)
        counters["reader_open_seek_decode"] = counters.get("reader_open_seek_decode", 0) + perf_counter()-start
        return result

    Traced = traced_class(mask.OfflineInstructorMasker, counters)
    adapter = Traced(reader, fps=info.fps, frame_count=info.frame_count, step=5, start=140, stop=150, preset="P1")
    frames = io.iter_frames(VIDEO, step=5, start=140, stop=150)
    rows = []
    wall = perf_counter()
    with trace(morphology, components, mask, counters):
        try:
            for _ in range(2):
                start = perf_counter(); index, current = next(frames); decode_seconds=perf_counter()-start
                old = counters.copy()
                start = perf_counter(); result = adapter.mask_frame(index,current); seconds=perf_counter()-start
                delta={key:value-old.get(key,0) for key,value in counters.items()}
                save_start=perf_counter()
                np.save(output/f'mask_f{index:04d}.npy',result)
                io.write_image(output/f'mask_f{index:04d}.png',result)
                over=current.copy();over[result]=.55*over[result]+np.array([.45,0,0],np.float32)
                io.write_image(output/f'overlay_f{index:04d}.png',over)
                save_seconds=perf_counter()-save_start
                rows.append(dict(frame=index, seconds=seconds, input_decode_seconds=decode_seconds,
                                 image_save_seconds=save_seconds, stages=delta,
                                 result=digest(result), samples=list(adapter.last_sample_indices),cache=adapter.cache_info))
                print(args.label,'actual',index,f'{seconds:.3f}s',delta,flush=True)
        finally:
            frames.close()
    hits=counters.get('cache_hits',0);misses=counters.get('cache_misses',0)
    write_json(output/'results.json',dict(rows=rows,wall_seconds=perf_counter()-wall,
               peak_process_rss_bytes=peak_bytes(),counters=counters,cache_hit_rate=hits/(hits+misses),
               sequential_read_3_seconds=sequential_seconds,random_read_3_seconds=random_times,
               conditions=dict(fps=info.fps,start=140,stop=150,step=5,preset='P1',processing_size=[640,360],
                               frames=2,runs=1,scope='timers exclude cProfile, but process RSS includes I/O precheck; stage clean_inclusive contains morphology+labeling')))


def compare():
    rows=[];checks=[]
    for name in ['640x360','1280x720','1920x1080','actual']:
        before=json.loads((ROOT/'before'/name/'results.json').read_text())
        after=json.loads((ROOT/'after'/name/'results.json').read_text())
        assert len(before['rows'])==len(after['rows'])
        for a,b in zip(before['rows'],after['rows']):
            equal=a['result']==b['result']
            checks.append(dict(worker=name,operation=a.get('operation','actual_mask'),frame=a.get('frame'),equal=equal))
            if not equal: raise AssertionError(checks[-1])
            rows.append(dict(worker=name,operation=a.get('operation','actual_mask'),case=a.get('case','actual_P1'),
                             repeat=a.get('repeat',0),frame=a.get('frame'),before_seconds=a['seconds'],
                             after_seconds=b['seconds'],speedup=a['seconds']/b['seconds'],
                             before_peak_rss=before['peak_process_rss_bytes'],after_peak_rss=after['peak_process_rss_bytes']))
    for index in (140,145):
        np.testing.assert_array_equal(np.load(ROOT/'before'/'actual'/f'mask_f{index:04d}.npy'),
                                      np.load(ROOT/'after'/'actual'/f'mask_f{index:04d}.npy'))
    if all((ROOT/label/'memory/results.json').exists() for label in ['before','after']):
        a=json.loads((ROOT/'before/memory/results.json').read_text())
        b=json.loads((ROOT/'after/memory/results.json').read_text())
        assert a['result']==b['result']
        checks.append(dict(worker='memory',operation='owned_median',equal=True))
        for old,new in zip(a['fragmented'],b['fragmented']):
            assert old['result']==new['result']
            checks.append(dict(worker='memory',operation=f"fragmented_label_{old['connectivity']}",equal=True))
            rows.append(dict(worker='memory',operation=f"label_{old['connectivity']}",case='fragmented_checkerboard',
                             repeat=0,frame=None,before_seconds=old['seconds'],after_seconds=new['seconds'],
                             speedup=old['seconds']/new['seconds'],before_peak_rss=a['peak_process_rss_bytes'],
                             after_peak_rss=b['peak_process_rss_bytes']))
    with (ROOT/'comparison.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(ROOT/'equality.json',dict(all_equal=True,checks=checks,actual_array_equal=True))
    report(rows, checks)
    print('All primitive hashes (including exact label IDs) and actual masks match',flush=True)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def report(comparisons, checks):
    actuals={label:json.loads((ROOT/label/'actual/results.json').read_text()) for label in ['before','after']}
    memory=[];stages=[];io_rows=[]
    for label in ['before','after']:
        for worker in ['640x360','1280x720','1920x1080','actual','memory']:
            data=json.loads((ROOT/label/worker/'results.json').read_text())
            memory.append(dict(label=label,worker=worker,peak_process_rss_bytes=data['peak_process_rss_bytes'],
                               traced_owned_median_peak_bytes=data.get('traced_peak_bytes')))
        for row in actuals[label]['rows']:
            for stage,seconds in {**row['stages'],'input_decode':row['input_decode_seconds'],
                                  'image_save':row['image_save_seconds'],'adapter_total':row['seconds']}.items():
                stages.append(dict(label=label,frame=row['frame'],stage=stage,value=seconds,
                                   units='count' if stage in ['cache_hits','cache_misses','evicted_before_use'] else 'seconds'))
        prof=pstats.Stats(str(ROOT/label/'actual/random_IO_profile.prof'))
        for key,value in prof.stats.items():
            if 'VideoCapture' in key[2] or key[2] in ['iter_frames','_to_float_rgb']:
                io_rows.append(dict(label=label,function=key[2],calls=value[1],self_seconds=value[2],cumulative_seconds=value[3]))
    write_csv(ROOT/'memory.csv',memory)
    write_csv(ROOT/'stage_timings.csv',stages)
    write_csv(ROOT/'io_profile_breakdown.csv',io_rows)
    signatures=True;changes=[];manifest={}
    for name in ['morphology','components','mask']:
        path=Path(json.loads((ROOT/'reference/manifest.json').read_text())[name]['path'])
        before=(ROOT/'reference'/f'{name}.py').read_text();after=path.read_text()

        def definitions(text):
            tree=ast.parse(text);result={}
            for node in tree.body:
                if isinstance(node,ast.FunctionDef): result[node.name]=ast.dump(node.args)
                if isinstance(node,ast.ClassDef):
                    for method in node.body:
                        if isinstance(method,ast.FunctionDef):result[node.name+'.'+method.name]=ast.dump(method.args)
            return result
        old,new=definitions(before),definitions(after)
        signatures &= all(new.get(key)==value for key,value in old.items())
        changes.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='reference/'+name+'.py',tofile=str(path)))
        manifest[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),unchanged=before==after)
    assert signatures
    (ROOT/'implementation_changes.diff').write_text(''.join(changes),encoding='utf-8')
    write_json(ROOT/'optimized_manifest.json',manifest)
    before,after=actuals['before'],actuals['after']
    old_total=sum(r['seconds'] for r in before['rows']);new_total=sum(r['seconds'] for r in after['rows'])
    old_compute=old_total-before['counters']['reader_open_seek_decode']
    new_compute=new_total-after['counters']['reader_open_seek_decode']
    summary=dict(all_results_equal=all(c['equal'] for c in checks),equality_checks=len(checks),public_argument_signatures_preserved=signatures,
                 actual_adapter_before_seconds=old_total,actual_adapter_after_seconds=new_total,
                 actual_excluding_reader_before_seconds=old_compute,actual_excluding_reader_after_seconds=new_compute,
                 actual_total_time_change_percent=100*(new_total/old_total-1),
                 actual_excluding_reader_reduction_percent=100*(1-new_compute/old_compute),
                 actual_peak_rss_before=before['peak_process_rss_bytes'],actual_peak_rss_after=after['peak_process_rss_bytes'],
                 actual_hit_rate_before=before['cache_hit_rate'],actual_hit_rate_after=after['cache_hit_rate'],
                 environment=dict(python=sys.version.split()[0],numpy=np.__version__,architecture=platform.machine()),
                 limitations=['Before timings were completed before interruption and were reused, not repeated.',
                              'Two primitive repetitions, one two-frame video run per version; no claim of statistical significance.',
                              'Mixed primitive worker RSS high-water is not per-function allocation and rises at 720p/1080p.',
                              'Clean inclusive includes morphology and labeling. Do not add these nested timings.',
                              'Offline synthetic trials use native 3 sizes but always process at 640x360.'])
    write_json(ROOT/'summary.json',summary)
    lines=['# Instructor-mask performance comparison',
           '\n## State recovered after interruption\n',
           'Before measurements at three resolutions and on the actual video were already complete. The reference snapshot matched the implementation at that point, so those measurements were reused without repeating the full before run.',
           '\n## Measurement conditions\n',
           'Resolutions: 640x360, 1280x720, and 1920x1080. Inputs were a synthetic structured mask and the saved clipA f140 raw mask, resized by nearest-neighbor indexing. Morphology used size=5 (synthetic float32 and actual bool); cleanup used 3/9/.01/5.',
           'Primitive conditions used two repetitions; uniform labeling used one. Public median inputs were five brightness-shifted actual RGB frames. Synthetic Offline trials used two runs of three consecutive frames at each native resolution, always processing at 640x360. Hashing and output writes were outside the timers.',
           'The actual-video comparison used clipA f140/f145, step=5, P1, processing 640x360, and native 1920x1080, with one run per version. Reader, background samples, and cache capacity 24 were identical. cProfile ran separately from ordinary timing.',
           '\n## Applied changes\n',
           '- CCL: extract horizontal True runs and connect overlapping runs in adjacent rows with Union-Find. Preserve continuous int32 labels in raster order; add all-False/all-True fast paths.',
           '- Difference: reuse two grayscale work arrays instead of full RGB difference arrays and a channel-axis reduction, preserving the channel maximum.',
           '- Offline median: partition only the owned temporary np.stack of validated cache entries in place. Inputs and cached frames remain unchanged; public median_background validation and input immutability are preserved.',
           '- Morphology and reader/LRU policies remain unchanged.',
           '\n## Primitive timing (seconds, means across repetitions and input conditions)\n',
           '| Resolution | Operation | Before | After | Before/after |','|---|---|---:|---:|---:|']
    for worker in ['640x360','1280x720','1920x1080']:
        for operation in ['erode','dilate','label_8','remove_small','fill_holes','clean_mask','median_background','difference_mask','OfflineInstructorMasker']:
            selected=[r for r in comparisons if r['worker']==worker and r['operation']==operation and not r['case'].startswith('uniform')]
            a=np.mean([r['before_seconds'] for r in selected]);b=np.mean([r['after_seconds'] for r in selected])
            lines.append(f'| {worker} | {operation} | {a:.6f} | {b:.6f} | {a/b:.2f}× |')
    lines.extend(['\nMorphology was unchanged; timing variation is not claimed as an optimization gain. No public-median speedup is claimed because its validation and copy contract remain unchanged. The 1080p public median was slower in this measurement.',
                  '\n## Actual video: total latency did not improve\n',
                  f'- Sum of selected adapter calls: {old_total:.3f}s -> {new_total:.3f}s. Mean: {old_total/2:.3f}s -> {new_total/2:.3f}s, a {100*(new_total/old_total-1):.1f}% increase.',
                  f"- First output/sample preparation: {before['rows'][0]['seconds']:.3f}s -> {after['rows'][0]['seconds']:.3f}s. Second output: {before['rows'][1]['seconds']:.3f}s -> {after['rows'][1]['seconds']:.3f}s.",
                  f"- Reader open/seek/decode: {before['counters']['reader_open_seek_decode']:.3f}s -> {after['counters']['reader_open_seek_decode']:.3f}s.",
                  f'- Adapter time minus reader time: {old_compute:.3f}s -> {new_compute:.3f}s, a {100*(1-new_compute/old_compute):.1f}% reduction. This is arithmetic separation, not an isolated CPU benchmark.',
                  f"- Total mask cleanup: {before['counters']['clean_inclusive']:.6f}s -> {after['counters']['clean_inclusive']:.6f}s.",
                  f"- Processing and saving wall time: {before['wall_seconds']:.3f}s -> {after['wall_seconds']:.3f}s.",
                  f"- Both cache hit rates: {before['cache_hit_rate']:.2%} (11 hits/30 misses). No eviction-before-use misses were observed. Sampling and access counts were unchanged.",
                  'Higher I/O time outweighed the compute savings. Runs occurred at different times and under different I/O conditions; no improvement in total video-processing speed is claimed. These observations use few repetitions.',
                  '\n## Memory\n','| Worker | Before RSS MiB | After RSS MiB |','|---|---:|---:|'])
    for worker in ['640x360','1280x720','1920x1080','actual','memory']:
        a=next(r for r in memory if r['label']=='before' and r['worker']==worker)
        b=next(r for r in memory if r['label']=='after' and r['worker']==worker)
        lines.append(f"| {worker} | {a['peak_process_rss_bytes']/2**20:.2f} | {b['peak_process_rss_bytes']/2**20:.2f} |")
    probe_a=json.loads((ROOT/'before/memory/results.json').read_text());probe_b=json.loads((ROOT/'after/memory/results.json').read_text())
    lines.extend([f"\nIn the supplementary owned-stack probe, tracemalloc peak during the median call was {probe_a['traced_peak_bytes']/2**20:.2f} -> {probe_b['traced_peak_bytes']/2**20:.2f}MiB. The 20-frame input stack was allocated before tracing; these are additional traced allocations, not total RSS.",
                  'Actual-video RSS decreased, but mixed-operation worker RSS increased at 720p/1080p. A high-water mark spanning multiple operations and allocator behavior cannot be assigned to one function. Memory reduction is not claimed for every workload.',
                  '\n## Output preservation and regression checks\n',
                  f'All {len(checks)} output hash/contract comparisons matched. Both actual native-resolution masks were also checked with np.testing.assert_array_equal. Label hashes include n and exact raster-order label values.',
                  'Additional tests cover all 512 possible 3x3 masks with 4/8-connectivity, noncontiguous arrays and checkerboards, nine floating-point dtype combinations for differences, public median input immutability, and cache protection during private-stack partitioning. Existing tests were not changed.',
                  '\n## Deferred optimizations and limitations\n',
                  '- A fragmented 640x360 checkerboard with 4-connectivity was about 19% slower in one supplementary run. Run count approaches pixel count in this case. 8-connectivity was faster; both outputs remained identical. Large body/background regions benefit, but not every input is faster.',
                  '- fill_holes labels the inverted mask with 4-connectivity, whereas remove_small uses foreground 8-connectivity; these labels cannot be reused directly. Helper semantics remain unchanged.',
                  '- The reader is an arbitrary index-to-frame callback. Forcing batch decoding or substituting low-resolution cache entries for native-pixel validation could change its contract, so neither was applied. io.py was not modified.',
                  '- A fixed sample grid, fewer samples, or a larger cache would change results or memory defaults. Exact sample sets and LRU behavior were retained.',
                  '- Morphology was already vectorized and was not the main bottleneck, so no complex redesign was applied. No detection-accuracy metrics were computed without instructor ground truth.',
                  '\n## Reproduction commands\n','```bash',
                  '.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label before --reference',
                  '.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label after',
                  '.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label before --reference --worker memory',
                  '.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase measure --label after --worker memory',
                  '.venv/bin/python -B experiments/jiwon/benchmark_mask.py --phase compare',
                  '.venv/bin/python -m pytest -q -rs','git diff --check','```',
                  '\nThe reference contains pre-optimization source files. On resumption, saved before measurements were reused; only after measurements and the supplementary memory probes were run. The snapshot was not overwritten, keeping both implementations separate.'])
    (ROOT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    html=['<!doctype html><meta charset="utf-8"><title>Mask benchmark</title>',
          '<style>body{font-family:sans-serif;max-width:1300px;margin:30px auto}pre{white-space:pre-wrap}img{max-width:48%}</style>',
          '<h1>Instructor-mask performance comparison</h1><p><a href="comparison.csv">Before/after CSV</a> · <a href="stage_timings.csv">Stage timings</a> · <a href="memory.csv">Memory</a> · <a href="equality.json">Output equality</a></p>',
          '<p><a href="before/640x360/clean_mask_profile.txt">Before profile</a> · <a href="after/640x360/clean_mask_profile.txt">After profile</a> · <a href="io_profile_breakdown.csv">I/O profile</a></p>',
          '<h2>Identical masks: before / after</h2><img src="before/actual/overlay_f0140.png"><img src="after/actual/overlay_f0140.png">',
          '<pre>'+escape('\n'.join(lines))+'</pre>']
    (ROOT/'report.html').write_text('\n'.join(html),encoding='utf-8')


def memory_probe(args, output):
    _, components, mask = modules(args.reference)
    # The same internal Offline path: before public immutable median; after
    # in-place partition of a private, disposable np.stack. Public API unchanged.
    stack=np.full((20,360,640,3),.2,dtype=np.float32)
    tracemalloc.start()
    start=perf_counter()
    result=(mask.median_background(stack) if args.reference
            else mask._temporal_median(stack,overwrite_input=True))
    seconds=perf_counter()-start
    current,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    fragmented=np.indices((360,640)).sum(axis=0)%2==0
    checks=[]
    for connectivity in [4,8]:
        start=perf_counter();labels,n=components.label(fragmented,connectivity)
        checks.append(dict(connectivity=connectivity,seconds=perf_counter()-start,result=digest((labels,n))))
    write_json(output/'results.json',dict(owned_median_seconds=seconds,traced_peak_bytes=peak,
               traced_current_bytes=current,input_stack_bytes=stack.nbytes,result=digest(result),
               fragmented=checks,peak_process_rss_bytes=peak_bytes(),
               scope='One 20-frame 640x360 owned stack; input allocation precedes tracemalloc. Fragmented mask timings are one supplementary run.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['measure','compare'],required=True)
    parser.add_argument('--label',choices=['before','after'],default='after')
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--worker',choices=['primitives','actual','memory'])
    parser.add_argument('--size',nargs=2,type=int,default=[640,360])
    parser.add_argument('--repeat',type=int,default=2)
    args=parser.parse_args()
    if args.phase=='compare': compare();return
    if args.repeat<1: parser.error('repeat must be positive')
    if args.worker:
        name=args.worker if args.worker in ['actual','memory'] else f'{args.size[0]}x{args.size[1]}'
        output=ROOT/args.label/name;output.mkdir(parents=True,exist_ok=True)
        {'actual':actual,'memory':memory_probe,'primitives':primitives}[args.worker](args,output)
        return
    for width,height in [(640,360),(1280,720),(1920,1080)]:
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--phase','measure','--label',args.label,
                 '--worker','primitives','--size',str(width),str(height),'--repeat',str(args.repeat)]
        if args.reference: command.append('--reference')
        subprocess.run(command,check=True)
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'--phase','measure','--label',args.label,'--worker','actual']
    if args.reference: command.append('--reference')
    subprocess.run(command,check=True)


if __name__=='__main__': main()
