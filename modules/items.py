"""Детекторы предметов и уточнение небольших объектов в области лица."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


FOODS = {"banana", "apple", "sandwich", "orange", "broccoli", "carrot",
         "hot dog", "pizza", "donut", "cake"}


# Размеры экспортированных ONNX. Фиксируем и поля кадра в режиме PyTorch.
BASE_SIZE = (288, 416)
ITEM_SIZE = (448, 448)


def predict(network, image, threshold, *, size=BASE_SIZE):
    output = network.predict(image, conf=threshold, imgsz=size, rect=False, verbose=False)[0]
    for xy, label, score in zip(output.boxes.xyxy.tolist(), output.boxes.cls.tolist(),
                                output.boxes.conf.tolist()):
        x, y, r, b = map(round, xy)
        if r <= x or b <= y:
            continue
        label = output.names[int(label)]
        if label in FOODS:
            label = "food"
        if label in {"person", "food", "cell phone", "sleeping", "bottle"}:
            yield label, score, (x, y, r-x, b-y)


@dataclass
class Pose:
    box: tuple
    wrists: list
    nose: tuple
    ears: list
    scale: float

    @classmethod
    def from_points(cls, xyxy, points):
        x, y, r, b = map(round, xyxy)
        wrists = [(u, v) for u, v, score in points[9:11] if score >= .35]
        ears = [(u, v) for u, v, score in points[3:5] if score >= .35]
        eyes = [p[:2] for p in points[1:3] if p[2] >= .35]
        span = math.dist(*eyes) if len(eyes) == 2 else 0
        scale = max((b-y) * .15, min((b-y) * .30, span))
        return cls((x, y, r-x, b-y), wrists, tuple(points[0]), ears, scale)

    def near_ear(self, box):
        x, y, w, h = box
        center = (x+w/2, y+h/2)
        return (max(w, h) <= 3*self.scale and
                any(math.dist(center, ear) <= 1.1*self.scale for ear in self.ears))

    def holds_phone(self, box):
        x, y, w, h = box
        center = (x+w/2, y+h/2)
        reach = max(12, self.box[2]*.17, max(w, h)*.65)
        return self.near_ear(box) or any(math.dist(center, p) <= reach for p in self.wrists)

    def head_phones(self, network, frame, threshold):
        """Повторный поиск телефона около уха, даже если кисть перекрыта."""
        nx, ny, prob = self.nose
        if not self.ears or prob < .4 or self.scale < 12:
            return
        r = int(3.7*self.scale)
        x, y = int(nx), int(ny+.5*self.scale)
        x0, y0 = max(0, x-r), max(0, y-r)
        patch = frame[y0:y+r, x0:x+r]
        if not patch.size or patch.shape == frame.shape:
            return
        for kind, score, (l, t, w, h) in predict(network, patch, max(.5, threshold)):
            box = (l+x0, t+y0, w, h)
            if kind == "cell phone" and self.near_ear(box):
                yield kind, score, box

    def hand_items(self, base, items, frame, threshold):
        """Ищем предмет рядом с кистью. Сам жест не считается событием."""
        nx, ny, prob = self.nose
        if not self.wrists or prob < .45 or self.scale < 12:
            return
        wx, wy = min(self.wrists, key=lambda wrist: math.dist(wrist, (nx, ny)))
        height = self.box[3]
        if math.hypot(nx-wx, ny-wy) > .43*height:
            return
        midpoint = ((nx+wx)/2, (ny+wy)/2)
        # У поднятой бутылки за кистью остаётся часть корпуса и дно.
        grip = (wx + (nx-wx)/4, wy + (ny-wy)/4)
        side = 1 if wx < nx else -1
        lateral = abs(wx-nx) > .12*height
        views = [(base, .78, 0, False), (items, .48, side*65 if lateral else 0, False)]
        # При поднятом дне горлышко ниже кисти. На более широком фрагменте
        # бутылка помещается целиком, а поворот ставит её горлышком вверх.
        if lateral and wy <= ny + .10*height:
            views.extend((base, 1.20, side*angle, True) for angle in (120, 135))
        found_bottle = False
        for net, fraction, angle, raised in views:
            if raised and found_bottle:
                break
            center = grip if raised else midpoint
            span = max(80, int(height*fraction))
            # Для маленьких прозрачных бутылок сразу выводим квадрат на вход
            # базовой сети. Так поворот и изменение размера требуют одной интерполяции.
            size = min(BASE_SIZE) if raised else span
            scale = size / span
            tr = cv2.getRotationMatrix2D(center, angle, scale)
            tr[:, 2] += np.array([size/2, size/2]) - center
            patch = cv2.warpAffine(frame, tr, (size, size), borderValue=(114,114,114))
            reverse = cv2.invertAffineTransform(tr)
            for label, score, (x,y,w,h) in predict(net, patch, max(.45, threshold),
                                                  size=ITEM_SIZE if net is items else BASE_SIZE):
                if label not in ("food", "bottle"):
                    continue
                if raised:
                    if label != "bottle" or h < 1.25*w:
                        continue
                    # Проверяем контакт до обратного поворота, пока рамка
                    # не расширена до прямоугольника по осям исходного кадра.
                    face = tr @ (nx, ny, 1)
                    u, v = tr @ (wx, wy, 1)
                    if (math.dist(face, (x+w/2, y)) > .15*height*scale or
                            math.hypot(max(x-u, 0, u-x-w), max(y-v, 0, v-y-h)) > .12*height*scale):
                        continue
                corners = np.array([[[x,y], [x+w,y], [x,y+h], [x+w,y+h]]], np.float32)
                pts = cv2.transform(corners, reverse)[0]
                left, top = np.maximum(pts.min(axis=0), 0).astype(int)
                r, b = np.minimum(pts.max(axis=0), frame.shape[1::-1]).astype(int)
                if r <= left or b <= top:
                    continue
                dist = math.hypot(max(left-wx, 0, wx-r), max(top-wy, 0, wy-b))
                if dist <= .12*height:
                    found_bottle |= label == "bottle"
                    yield label, score, tuple(map(int, (left, top, r-left, b-top)))


def tilted_bottles(network, frame, threshold, pose):
    """На крупном плане дно и кисть могут выйти за нижний край кадра."""
    h, w = frame.shape[:2]
    nx, ny, conf = pose.nose
    if pose.box[3] < .6*h or conf < .5 or pose.wrists:
        return
    for angle in (45, -45):
        tr = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        size = round(abs(tr[0, 0])*w+abs(tr[0, 1])*h)
        tr[:, 2] += [(size-w)/2, (size-h)/2]
        image = cv2.warpAffine(frame, tr, (size, size), borderValue=(114,114,114))
        reverse = cv2.invertAffineTransform(tr)
        for label, score, (x,y,bw,bh) in predict(network, image, max(threshold,.55)):
            if label != "bottle" or bh < .28*h or bh < bw:
                continue
            pts = cv2.transform(np.array([[[x,y],[x+bw,y],[x,y+bh],[x+bw,y+bh]]],
                                         np.float32), reverse)[0]
            left, top = np.maximum(pts.min(axis=0), 0).astype(int)
            r, b = np.minimum(pts.max(axis=0), [w,h]).astype(int)
            if (r > left and b > top and b >= .9*h
                    and math.hypot(max(left-nx, 0, nx-r), max(top-ny, 0, ny-b)) <= h*.35):
                yield label, score, tuple(map(int, (left, top, r-left, b-top)))
                return
