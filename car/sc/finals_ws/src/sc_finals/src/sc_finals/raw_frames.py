"""Raw frames of a practice round (11-18, user: rounds to collect pictures, then train the recognisers): every picture
the round takes, as the camera gave it -- the result pictures have the boxes drawn on them and cannot be used.

finals_node makes one with the launch argument raw_frames:=true, never in a race (a referee host is set): the round
must not spend anything on it then. A background thread writes the files, so the round does not wait for the disk;
when it falls behind (QUEUE frames waiting) a frame is dropped and counted instead. A light's wait takes a picture
every 0.2 s for up to 30 s: of those at most one per LIGHT_EVERY_S is kept.

Files, in the round's output directory: raw/NNNN_<point>_<source>_<k>.jpg (colour and mono, JPEG 95) or .npy (the
thermal temperatures), and raw/index.jsonl, a line per file: n, point, source, k, stamp (mission clock), file, camera
(the frame's meta), and the car's pose (map x, y, yaw) when the frames were taken."""
import json
import os
import queue
import re
import threading

import numpy as np

QUEUE = 64              # frames waiting to be written before new ones are dropped
LIGHT_EVERY_S = 0.5     # a light's wait: at most one picture kept per this many seconds


class RawFrames:
    def __init__(self, out_dir, threaded=True):
        """out_dir: the round's output directory, or a callable giving it (the reporter's, known once it started)."""
        self.out_dir = out_dir
        self.n, self.written, self.dropped = 0, 0, 0
        self.last = {}                                  # point -> stamp of its last light picture kept
        self.threaded = threaded
        self.todo = queue.Queue(maxsize=QUEUE)
        self.thread = None
        if threaded:
            self.thread = threading.Thread(target=self._work, name='sc_raw', daemon=True)
            self.thread.start()

    def put(self, point, source, frames, pose=None, light=False):
        """Keep these frames of point from source (a light's: at most one per LIGHT_EVERY_S); never raises, never
        waits."""
        try:
            for k, f in enumerate(frames or []):
                if f is None or getattr(f, 'image', None) is None:
                    continue
                if light:
                    if f.stamp - self.last.get(point, -1e9) < LIGHT_EVERY_S:
                        continue
                    self.last[point] = f.stamp
                self.n += 1
                job = (self.n, point, source, k, f, pose)
                if self.threaded:
                    try:
                        self.todo.put_nowait(job)
                    except queue.Full:
                        self.dropped += 1
                else:
                    self._write(job)
        except Exception:                               # pictures for later must never stop the round
            self.dropped += 1

    def close(self, wait_s=10.0):
        """Write what is waiting (at most wait_s); (written, dropped)."""
        if self.thread is not None:
            try:
                self.todo.put(None, timeout=wait_s)
            except queue.Full:
                pass
            self.thread.join(wait_s)
            self.thread = None
        return self.written, self.dropped

    def _work(self):
        while True:
            job = self.todo.get()
            if job is None:
                return
            self._write(job)

    def _dir(self):
        out = self.out_dir() if callable(self.out_dir) else self.out_dir
        d = os.path.join(os.path.expanduser(out), 'raw')
        os.makedirs(d, exist_ok=True)
        return d

    def _write(self, job):
        n, point, source, k, f, pose = job
        try:
            import cv2
            d = self._dir()
            stem = '%04d_%s_%s_%d' % (n, re.sub(r'[^A-Za-z0-9_@]+', '_', str(point)), source, k)
            image = f.image
            if image.ndim == 2 and image.dtype != np.uint8:      # thermal temperatures
                name = stem + '.npy'
                np.save(os.path.join(d, name), image)
            else:
                name = stem + '.jpg'
                if not cv2.imwrite(os.path.join(d, name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError('cv2.imwrite failed')
            line = {'n': n, 'point': point, 'source': source, 'k': k, 'stamp': round(float(f.stamp), 3),
                    'file': name, 'camera': (f.meta or {}).get('camera', source),
                    'pose': [round(float(v), 4) for v in pose] if pose else None}
            with open(os.path.join(d, 'index.jsonl'), 'a', encoding='utf-8') as idx:
                idx.write(json.dumps(line, ensure_ascii=False) + '\n')
            self.written += 1
        except Exception:
            self.dropped += 1
