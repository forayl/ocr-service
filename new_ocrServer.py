import base64
import datetime
import logging
import os
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from logging.handlers import TimedRotatingFileHandler
from typing import Any


class _FilteredStderr:
    def __init__(self, raw_stream, muted_substrings):
        self._raw_stream = raw_stream
        self._muted_substrings = tuple(muted_substrings)

    def write(self, data):
        text = str(data)
        if any(marker in text for marker in self._muted_substrings):
            return len(text)
        return self._raw_stream.write(text)

    def flush(self):
        return self._raw_stream.flush()

    def __getattr__(self, name):
        return getattr(self._raw_stream, name)


def suppress_runtime_noise():
    warnings.filterwarnings("ignore", message=r".*No ccache found.*", category=UserWarning)
    sys.stderr = _FilteredStderr(
        sys.stderr,
        muted_substrings=(
            "用提供的模式无法找到文件",
            "No ccache found.",
            "WARNING: Logging before InitGoogleLogging() is written to STDERR",
        ),
    )


suppress_runtime_noise()


def _cpu_mode_requested_from_argv():
    argv = sys.argv[1:]
    for i, token in enumerate(argv):
        lowered = token.lower()
        if lowered.startswith("--use_gpu="):
            value = lowered.split("=", 1)[1].strip()
            return value in ("0", "false", "no", "n", "off")
        if lowered == "--use_gpu" and i + 1 < len(argv):
            value = argv[i + 1].strip().lower()
            return value in ("0", "false", "no", "n", "off")
    return False


# Must be set before importing paddle/paddleocr for CPU startup reliability.
if _cpu_mode_requested_from_argv():
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")


def app_base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def bundled_path(*parts):
    return os.path.join(app_base_dir(), *parts)


def bundled_data_path(*parts):
    if getattr(sys, "frozen", False):
        return os.path.join(getattr(sys, "_MEIPASS", app_base_dir()), *parts)
    return bundled_path(*parts)


def prepare_gpu_dll_search_path():
    roots = []
    if getattr(sys, "frozen", False):
        roots.append(getattr(sys, "_MEIPASS", app_base_dir()))
    roots.extend(sys.path)

    seen = set()
    dll_dirs = []
    for root in roots:
        nvidia_root = os.path.join(root, "nvidia")
        if not os.path.isdir(nvidia_root):
            continue
        for current, _, _ in os.walk(nvidia_root):
            if os.path.basename(current).lower() == "bin" and current not in seen:
                seen.add(current)
                dll_dirs.append(current)

    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join(dll_dirs + [os.environ.get("PATH", "")])
        for dll_dir in dll_dirs:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(dll_dir)


prepare_gpu_dll_search_path()

import cv2
import flask
import numpy as np
from PIL import Image

# PaddleOCR 3.x is the Python package line that supports PP-OCRv5.
from paddleocr import PaddleOCR, TextRecognition

try:
    from adc_util import base64_to_image, getXMLInfo
except ImportError:
    def base64_to_image(image_base64: str):
        image_bytes = base64.b64decode(image_base64)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    def getXMLInfo(label_file):
        tree = ET.parse(label_file)
        result = {}
        for obj in tree.findall(".//object"):
            name = obj.findtext("name", default="unknown")
            box = obj.find("bndbox")
            if box is None:
                continue
            coords = [int(float(box.findtext(tag, default="0"))) for tag in ("xmin", "ymin", "xmax", "ymax")]
            result.setdefault(name, []).append(coords)
        return result


app = flask.Flask(__name__)
ocrModel = None
recModel = None
slashModel = None
slashRecModel = None
defaultDet = False


def get_current_time():
    t = datetime.datetime.now()
    return "{}_{}_{}_{}_{}_{}_{}".format(t.year, t.month, t.day, t.hour, t.minute, t.second, t.microsecond)


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def read_request_image():
    raw_image = flask.request.files["image"]
    raw_image = Image.open(raw_image).convert("RGBA")
    return cv2.cvtColor(np.array(raw_image), cv2.COLOR_RGBA2BGR)


def ensure_model_yml_global(model_dir, model_name):
    """PaddleOCR 3.x/PaddleX requires Global.model_name in local inference.yml."""
    yml_path = os.path.join(model_dir, "inference.yml")
    if not os.path.exists(yml_path):
        return
    with open(yml_path, "r", encoding="utf-8") as f:
        content = f.read()

    global_block = re.search(r"(?ms)^Global:\s*\n((?:^[ \t].*\n?)*)", content)
    if global_block:
        block_text = global_block.group(0)
        if re.search(r"(?m)^[ \t]+model_name:\s*", block_text):
            updated = re.sub(
                r"(?m)^([ \t]+model_name:\s*).*$",
                rf"\1{model_name}",
                block_text,
                count=1,
            )
            if updated != block_text:
                content = content.replace(block_text, updated, 1)
                with open(yml_path, "w", encoding="utf-8") as f:
                    f.write(content)
            return

        updated = block_text + f"  model_name: {model_name}\n"
        content = content.replace(block_text, updated, 1)
        with open(yml_path, "w", encoding="utf-8") as f:
            f.write(content)
        return

    with open(yml_path, "w", encoding="utf-8") as f:
        f.write(f"Global:\n  model_name: {model_name}\n")
        f.write(content)


def model_name_from_yml(model_dir):
    yml_path = os.path.join(model_dir, "inference.yml")
    if not os.path.exists(yml_path):
        return ""

    with open(yml_path, "r", encoding="utf-8") as f:
        content = f.read()

    global_block = re.search(r"(?ms)^Global:\s*\n((?:^[ \t].*\n?)*)", content)
    if not global_block:
        return ""

    match = re.search(r"(?m)^[ \t]+model_name:\s*([^\n#]+)", global_block.group(0))
    if not match:
        return ""

    return match.group(1).strip().strip("\"'")


def resolve_model_name(model_dir, fallback_name):
    inferred = model_name_from_yml(model_dir)
    if inferred:
        return inferred
    return fallback_name


def validate_local_model_dir(model_dir, model_kind):
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"{model_kind} model directory not found: {model_dir}")

    required_files = ("inference.yml", "inference.json", "inference.pdiparams")
    missing = [name for name in required_files if not os.path.exists(os.path.join(model_dir, name))]
    if missing:
        raise FileNotFoundError(
            f"{model_kind} model directory is incomplete: {model_dir}; missing files: {', '.join(missing)}"
        )


def to_plain(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    return value


def first_result_dict(results):
    if not results:
        return {}
    result = results[0]
    if isinstance(result, dict):
        return result
    if hasattr(result, "json"):
        data = result.json
        if isinstance(data, dict):
            return data
    if hasattr(result, "__dict__"):
        return result.__dict__
    return {}


def recognize_one_line(model, image):
    data = first_result_dict(model.predict(image))
    text = data.get("rec_text") or data.get("text") or ""
    score = data.get("rec_score", data.get("score", 0.0))
    return [text, float(score)]


def recognize_text_only(model, image):
    return [recognize_one_line(model, image)]


def recognize_without_boxes(ocr_model, rec_model, image, det):
    if det:
        return [text_info for _, text_info in detect_and_recognize(ocr_model, image)]
    return recognize_text_only(rec_model, image)


def detect_and_recognize(model, image):
    data = first_result_dict(model.predict(image))
    texts = data.get("rec_texts") or []
    scores = data.get("rec_scores") or [0.0] * len(texts)
    boxes = data.get("dt_polys") or data.get("rec_polys") or data.get("boxes") or []
    rows = []
    for idx, text in enumerate(texts):
        box = to_plain(boxes[idx]) if idx < len(boxes) else []
        score = float(scores[idx]) if idx < len(scores) else 0.0
        rows.append([box, [text, score]])
    return rows


def top_left_from_box(box):
    if not box:
        return [0, 0]
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return [int(min(xs)), int(min(ys))]


def draw_ocr_annotations(image, annotations):
    canvas = image.copy()
    if canvas is None or canvas.size == 0:
        return image

    h, w = canvas.shape[:2]
    fallback_y = 26
    for item in annotations:
        box = to_plain(item.get("box") or [])
        text = str(item.get("text") or "")
        score = item.get("score")
        label = text if score is None else f"{text} ({float(score):.2f})"

        draw_x, draw_y = 8, fallback_y
        points = []
        for point in box:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                x = max(0, min(w - 1, int(float(point[0]))))
                y = max(0, min(h - 1, int(float(point[1]))))
                points.append([x, y])

        if len(points) >= 2:
            poly = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
            draw_x = points[0][0]
            draw_y = max(20, points[0][1] - 6)
        else:
            fallback_y = min(h - 10, fallback_y + 28)

        if label:
            draw_x = max(0, min(w - 1, draw_x))
            draw_y = max(20, min(h - 2, draw_y))
            cv2.putText(canvas, label, (draw_x, draw_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, label, (draw_x, draw_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    return canvas


def save_request_image(image, flow_name, suffix="ocr"):
    current_time = get_current_time()
    current_date = "_".join(current_time.split("_")[:3])
    save_root = bundled_path("images", flow_name, current_date)
    os.makedirs(save_root, exist_ok=True)
    safe_suffix = re.sub(r"[^0-9A-Za-z._-]+", "_", str(suffix))[:80] or "ocr"
    save_path = os.path.join(save_root, f"{current_time}__{safe_suffix}.jpg")
    cv2.imwrite(save_path, image)
    return save_path


def create_ppocrv5_models(args):
    det_dir = args.det_model_dir
    rec_dir = args.rec_model_dir
    det_model_name = resolve_model_name(det_dir, args.det_model_name)
    rec_model_name = resolve_model_name(rec_dir, args.rec_model_name)
    logging.info("Resolved det model name: %s", det_model_name)
    logging.info("Resolved rec model name: %s", rec_model_name)
    ensure_model_yml_global(det_dir, det_model_name)
    ensure_model_yml_global(rec_dir, rec_model_name)

    device = "gpu" if str_to_bool(args.use_gpu) else "cpu"
    import paddle

    if device == "gpu":
        if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            raise RuntimeError("GPU mode requested, but PaddlePaddle cannot find a CUDA GPU.")
        paddle.set_device("gpu")
    else:
        # Disable oneDNN (MKL-DNN) on CPU: Paddle 3.3.x PIR cannot handle
        # pir::ArrayAttribute<pir::DoubleAttribute> in the oneDNN instruction path.
        try:
            paddle.set_flags({"FLAGS_use_mkldnn": 0})
        except Exception:
            os.environ["FLAGS_use_mkldnn"] = "0"

    common_kwargs = {
        "device": device,
        "enable_hpi": False,
        "use_tensorrt": False,
    }
    if device == "cpu":
        common_kwargs["enable_mkldnn"] = False
    ocr_model = None
    if str_to_bool(args.det):
        ocr_model = PaddleOCR(
            text_detection_model_name=det_model_name,
            text_detection_model_dir=det_dir,
            text_recognition_model_name=rec_model_name,
            text_recognition_model_dir=rec_dir,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            **common_kwargs,
        )
    rec_model = TextRecognition(
        model_name=rec_model_name,
        model_dir=rec_dir,
        **common_kwargs,
    )
    return ocr_model, rec_model


@app.route("/ocrRecognize", methods=["POST"])
def ocrRecognize():
    raw_image = read_request_image()
    flow_name = flask.request.form.get("flowName", "ocrRecognize")
    result = []
    annotations = []
    if defaultDet:
        try:
            rows = detect_and_recognize(ocrModel, raw_image)
        except NotImplementedError as exc:
            # Paddle 3.3.x may fail on CPU+det due to oneDNN PIR op conversion.
            if "ConvertPirAttribute2RuntimeAttribute" in str(exc):
                logging.warning("CPU det path is unavailable in current Paddle runtime; fallback to rec-only.")
                rows = []
            else:
                raise

        if rows:
            best_box, best_info = max(rows, key=lambda item: item[1][1])
            result = [best_info]
            annotations = [{"box": best_box, "text": best_info[0], "score": best_info[1]}]

    if not result:
        result = recognize_text_only(recModel, raw_image)
        if result:
            annotations = [{"text": result[0][0], "score": result[0][1]}]

    save_image = draw_ocr_annotations(raw_image, annotations)
    base_suffix = result[0][0] if result else "ocr"
    save_request_image(raw_image, flow_name, f"{base_suffix}_raw")
    save_request_image(save_image, flow_name, f"{base_suffix}_annotated")
    return flask.jsonify({"result": result})


@app.route("/ocrRecognize_slash", methods=["POST"])
def ocrRecognize_slash():
    raw_image = read_request_image()
    flow_name = flask.request.form.get("flowName", "ocrRecognize_slash")
    result = recognize_without_boxes(slashModel, slashRecModel, raw_image, defaultDet)
    save_request_image(raw_image, flow_name, result[0][0] if result else "ocr")
    return flask.jsonify({"result": result})


@app.route("/multiRow_ocrRecognize", methods=["POST"])
def multiRow_ocrRecognize():
    raw_image = read_request_image()
    label = flask.request.files.get("label")
    bboxes_dict = getXMLInfo(label)
    result_dict = {}
    for name, bboxes in bboxes_dict.items():
        for xmin, ymin, xmax, ymax in bboxes:
            crop_image = raw_image[ymin:ymax, xmin:xmax].copy()
            text, score = recognize_one_line(recModel, crop_image)
            result_dict.setdefault(name, []).append([text, float(score)])
    return flask.jsonify(result_dict)


@app.route("/multiRowOcrRecognize", methods=["POST"])
def multiRowOcrRecognize():
    raw_image = read_request_image()
    result_dict = {"result": []}
    det = defaultDet
    flow_name = flask.request.form.get("flowName", "ocrRecognize")
    annotations = []

    if det:
        try:
            result = detect_and_recognize(ocrModel, raw_image)
        except NotImplementedError as exc:
            if "ConvertPirAttribute2RuntimeAttribute" in str(exc):
                logging.warning("CPU det path is unavailable in current Paddle runtime; fallback to rec-only.")
                result = []
                det = False
            else:
                raise
        logging.info("multiRowOcrRecognize result: %s", result)
        for boxes, text_info in result:
            result_dict["result"].append([top_left_from_box(boxes), text_info[0]])
            annotations.append({"box": boxes, "text": text_info[0], "score": text_info[1]})
    else:
        result = recognize_text_only(recModel, raw_image)
        logging.info("ocrRecognize result: %s", result)
        result_dict["result"] = result
        for text, score in result:
            annotations.append({"text": text, "score": score})

    suffix = "_".join([str(item[-1]) for item in result_dict["result"][:3]]) if result_dict["result"] else "ocr"
    save_image = draw_ocr_annotations(raw_image, annotations)
    save_request_image(raw_image, flow_name, f"{suffix}_raw")
    save_request_image(save_image, flow_name, f"{suffix}_annotated")
    return flask.jsonify(result_dict)


def setup_logging(host_port):
    logging.basicConfig(level=logging.INFO)
    log_format_str = "[%(asctime)s] %(pathname)s:%(lineno)d %(levelname)s - %(message)s"
    formatter = logging.Formatter(log_format_str)
    logs_dir = bundled_path("logs", f"info--{host_port.split(':')[-1]}", "info")
    os.makedirs(os.path.dirname(logs_dir), exist_ok=True)
    info_handler = TimedRotatingFileHandler(
        filename=logs_dir,
        when="MIDNIGHT",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    info_handler.suffix = "%Y-%m-%d"
    info_handler.extMatch = re.compile(r"^\d{4}-\d{2}-\d{2}(\.\w+)?$")
    info_handler.setLevel(logging.INFO)
    info_handler.setFormatter(formatter)
    logging.getLogger().addHandler(info_handler)
    app.logger.info("Logging is set up.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("PaddleOCRv5 Flask OCR server")
    parser.add_argument("--host_port", type=str, default="127.0.0.1:5001", help="服务端口默认127.0.0.1:5001")
    parser.add_argument("--language", type=str, default="ch", help="保留兼容参数；使用本地模型目录时不会下载内置模型")
    parser.add_argument("--use_gpu", type=str, default="true", help="whether use gpu or not")
    parser.add_argument("--det_model_dir", type=str, default=bundled_data_path("model", "det"))
    parser.add_argument("--rec_model_dir", type=str, default=bundled_data_path("model", "rec"))
    parser.add_argument("--det_model_name", type=str, default="PP-OCRv5_mobile_det")
    parser.add_argument("--rec_model_name", type=str, default="PP-OCRv5_mobile_rec")
    parser.add_argument("--det", type=str, default="false", help="whether use text detection by default")
    parser.add_argument("--debug", type=str, default="false")
    args = parser.parse_args()

    validate_local_model_dir(args.det_model_dir, "det")
    validate_local_model_dir(args.rec_model_dir, "rec")

    setup_logging(args.host_port)
    logging.info("Using local det model dir: %s", args.det_model_dir)
    logging.info("Using local rec model dir: %s", args.rec_model_dir)
    logging.info("Requested det model name: %s", args.det_model_name)
    logging.info("Requested rec model name: %s", args.rec_model_name)
    ocrModel, recModel = create_ppocrv5_models(args)
    slashModel, slashRecModel = ocrModel, recModel
    defaultDet = str_to_bool(args.det)
    logging.info("Default det mode: %s", defaultDet)

    host, port = args.host_port.split(":")
    app.run(host=host, port=int(port), threaded=False, debug=str_to_bool(args.debug))
