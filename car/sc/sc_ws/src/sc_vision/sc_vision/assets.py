"""Locate the package data (models, reference images, font).

Order: $SC_VISION_DATA, the installed share directory (colcon), then the source
tree next to this file (running straight from sc_ws/src via PYTHONPATH).
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def data_dir():
    env = os.environ.get('SC_VISION_DATA')
    if env and os.path.isdir(os.path.join(env, 'models')):
        return env
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory('sc_vision')
        if os.path.isdir(os.path.join(share, 'models')):
            return share
    except Exception:  # not installed / ament not sourced
        pass
    src = os.path.dirname(_HERE)
    if os.path.isdir(os.path.join(src, 'models')):
        return src
    raise FileNotFoundError('sc_vision data (models/, templates/, fonts/) not found; set SC_VISION_DATA')


def path(*parts):
    return os.path.join(data_dir(), *parts)


def yolo_model(backend=None):
    """The person detector file. backend (default $SC_PEOPLE_BACKEND): 'onnx' = models/yolo11n.onnx
    on ONNX Runtime, CPU only (what the finals robot runs); 'torch' = models/yolo11n.pt on
    ultralytics / torch (the original path). Unset: onnx when onnxruntime and the .onnx are there."""
    backend = backend or os.environ.get('SC_PEOPLE_BACKEND') or ''
    if backend not in ('', 'onnx', 'torch'):
        raise ValueError('SC_PEOPLE_BACKEND must be onnx or torch, not %r' % backend)
    onnx = path('models', 'yolo11n.onnx')
    if backend == 'onnx' or (not backend and os.path.isfile(onnx) and _has('onnxruntime')):
        return onnx
    return path('models', 'yolo11n.pt')


def _has(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


def ocr_dir():
    return path('models', 'ocr')


def traffic_parameters():
    return path('models', 'traffic_parameters.json')


def template_dir():
    return path('templates')


def font():
    return path('fonts', 'NotoSansSC.otf')
