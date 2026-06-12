from abc import ABC, abstractmethod
from pathlib import Path
import onnxruntime as ort
import cv2
import numpy as np


class DetectModel(ABC):
    @abstractmethod
    def predict(self, img):
        pass


class YoloModel(DetectModel):
    def __init__(self, config):
        self.config = config
        model_path = self.config['x']
        self.session = ort.InferenceSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name

    def prepr(self, img):
        if isinstance(img, (str, Path)):
            img = cv2.imread(str(img))

        self.orig_h, self.orig_w = img.shape[:2]

        img = cv2.resize(img, self.config['img_size_x'])
        img = img.astype(np.float32)
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

        return img

    def postpr(self, outputs):
        conf_threshold = self.config['conf_threshold_x']
        nms_threshold = self.config['nms_threshold_x']
        pred = np.squeeze(outputs[0])
        if pred.ndim != 2:
            return []

        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        box = []
        scr = []
        class_id = []

        for row in pred:
            x_center, y_center, w, h = row[:4]
            objectness = row[4]
            class_scr = row[5:]
            c_id = int(np.argmax(class_scr))
            x = float(objectness * class_scr[c_id])

            if x < conf_threshold:
                continue



            x_center *= self.orig_w / self.config['img_size_x'][0]
            y_center *= self.orig_h / self.config['img_size_x'][1]
            w *= self.orig_w / self.config['img_size_x'][0]
            h *= self.orig_h / self.config['img_size_x'][1]

            x1 = max(0, int(x_center - w / 2))
            y1 = max(0, int(y_center - h / 2))
            w = max(0, int(w))
            h = max(0, int(h))

            box.append([x1, y1, w, h])
            scr.append(x)
            class_id.append(c_id)

        indices = cv2.dnn.NMSBoxes(box, scr, conf_threshold, nms_threshold)
        if len(indices) == 0:
            return []

        detect = []
        for idx in np.array(indices).flatten():
            detect.append((class_id[idx], box[idx]))

        return detect

    def predict(self, image):
        inp = self.prepr(image)
        outputs = self.session.run(None, {self.input_name: inp})
        return self.postpr(outputs)


class VppModel(DetectModel):
    def __init__(self, config):
        self.config = config
        model_path = self.config['v++']
        self.session = ort.InferenceSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.window = shape[0]

        self.frames = []

    def prepr(self, img):
        if isinstance(img, (str, Path)):
            img = cv2.imread(str(img))

        self.orig_h, self.orig_w = img.shape[:2]

        img = cv2.resize(img, self.config['img_size_v++'])
        img = img.astype(np.float32)
        img = np.transpose(img, (2, 0, 1))

        return img

    def postpr(self, outputs):
        conf_threshold = self.config['conf_threshold_v++']
        nms_threshold = self.config['nms_threshold_v++']
        pred = outputs[0]
        pred = pred[-1]
        if pred.ndim != 2:
            return []

        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        box = []
        scr = []
        class_id = []

        for row in pred:
            x1, y1, x2, y2 = row[:4]
            objectness = row[4]
            class_scr = row[5:]
            c_id = int(np.argmax(class_scr))
            x = float(objectness * class_scr[c_id])

            if x < conf_threshold:
                continue

            x1 *= self.orig_w / self.config['img_size_v++'][0]
            x2 *= self.orig_w / self.config['img_size_v++'][0]
            y1 *= self.orig_h / self.config['img_size_v++'][1]
            y2 *= self.orig_h / self.config['img_size_v++'][1]

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            w = max(0, int(x2 - x1))
            h = max(0, int(y2 - y1))

            box.append([x1, y1, w, h])
            scr.append(x)
            class_id.append(c_id)

        indices = cv2.dnn.NMSBoxes(box, scr, conf_threshold, nms_threshold)
        if len(indices) == 0:
            return []

        detect = []
        for idx in np.array(indices).flatten():
            detect.append((class_id[idx], box[idx]))

        return detect

    def predict(self, image):
        inp = self.prepr(image)
        self.frames.append(inp)
        self.frames = self.frames[-self.window:]

        frames = self.frames.copy()
        while len(frames) < self.window:
            frames.insert(0, frames[0])

        inp = np.stack(frames, axis=0)
        outputs = self.session.run(None, {self.input_name: inp})
        return self.postpr(outputs)

    def reset(self):
        self.frames = []

