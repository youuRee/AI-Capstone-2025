

# web_ui5와 연동
# N 프레임마다 BEV + 승차/하차 카운팅 업데이트
# CCTV3 하차 카운트까지 /api/frame_info 에서 함께 반환

import os
import json
import cv2
import numpy as np
from flask import Flask, request, jsonify, Response
import re
import time
import glob

# 승차 카운트 함수 (기존)
from passenger_counting import *


app = Flask(__name__)
APP_ROOT = os.path.dirname(os.path.abspath(__file__))

# ===============================
# CCTV2 (행동/BEV용)
# ===============================
CCTV2_IMG_DIR = r"D:\AI-Hub\CCTV2\image_accident12_055B"
CCTV2_ANN_DIR = r"D:\AI-Hub\CCTV2\label_accident12_055B"

# ===============================
# CCTV3 (하차 카운팅용)
# ===============================
# 지금은 CCTV2랑 같은 이미지를 쓰지만,
# 나중에 바꾸고 싶으면 여기 경로만 변경하면 됨.
CCTV3_IMG_DIR = r"D:\AI-Hub\CCTV3\image_day_424C"
CCTV3_ANN_DIR = r"D:\AI-Hub\CCTV3\label_day_424C"

# ===============================
# CCTV1 (승차 카운팅용)
# ===============================
CCTV1_IMG_DIR = r"D:\AI-Hub\CCTV1\image_attend_098B"
CCTV1_ANN_DIR = r"D:\AI-Hub\CCTV1\label_attend_098B"  # optional


def natural_key(name):
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', name)]


# CCTV1 annotation 기준 전체 frame 리스트 (cctv1_frame 타임라인)
CCTV1_FRAME_LIST = sorted(
    (os.path.splitext(f)[0] for f in os.listdir(CCTV1_ANN_DIR) if f.endswith(".json")),
    key=natural_key
)
# frame 이름 → 인덱스 매핑
CCTV1_FRAME_INDEX = {name: i for i, name in enumerate(CCTV1_FRAME_LIST)}


# CCTV2 annotation 기준 전체 frame 리스트 (cctv2_frame 타임라인)
CCTV2_FRAME_LIST = sorted(
    (os.path.splitext(f)[0] for f in os.listdir(CCTV2_ANN_DIR) if f.endswith(".json")),
    key=natural_key
)
# frame 이름 → 인덱스 매핑
CCTV2_FRAME_INDEX = {name: i for i, name in enumerate(CCTV2_FRAME_LIST)}


# CCTV3 annotation 기준 전체 frame 리스트 (cctv3_frame 타임라인)
CCTV3_FRAME_LIST = sorted(
    (os.path.splitext(f)[0] for f in os.listdir(CCTV3_ANN_DIR) if f.endswith(".json")),
    key=natural_key
)
# frame 이름 → 인덱스 매핑
CCTV3_FRAME_INDEX = {name: i for i, name in enumerate(CCTV3_FRAME_LIST)}

# ------------------------------------------
# BEV / Homography 설정
# ------------------------------------------
H_IMG2BEV_PATH = r"C:\Users\user\bev-seat-ui\H_img2bev\accident12_055B.npy"
H_img2bev = np.load(H_IMG2BEV_PATH)

BEV_W, BEV_H = 200, 360
GRID_COLS = 6
GRID_ROWS = 12

DANGEROUS_ACTIONS = {"run", "lay down", "kick", "punch"}

# ------------------------------------------
# N 프레임마다 연산하기 위한 상태
# ------------------------------------------
N_INTERVAL = 5 # 예: 5프레임마다 BEV + 승차/하차 카운트 업데이트

PROCESS_STATE = {
    "last_idx": -1,
    "last_frame": None,
    "bev": [[0.0 for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)],
    "risk_actions": [],
    "on_total": 0,        # ← 누적 승차
    "off_total": 0,       # ← 누적 하차
    "passenger_count": 0,
    "step": 0,
    "cctv1_next_idx": 0,  # ← 다음에 처리할 CCTV1 인덱스
    "cctv3_next_idx": 0,  # ← 다음에 처리할 CCTV3 인덱스
    "on_count": 0,        # ← 누적 승차
    "off_count": 0,       # ← 누적 하차
}


ON_TRIGGER_NAME_1 = "[apt]attend_098B_100"
ON_TRIGGER_IDX_1  = CCTV1_FRAME_INDEX[ON_TRIGGER_NAME_1]

OFF_TRIGGER_NAME_3 = "[district]day_424C_230"
OFF_TRIGGER_IDX_3  = CCTV3_FRAME_INDEX[OFF_TRIGGER_NAME_3]



@app.get("/api/cctv1/frame_list")
def cctv1_frame_list():
    """
    CCTV1 frame 목록:
    - CCTV1_IMG_DIR 안의 이미지 파일 basename 리스트를 반환
    """
    return jsonify({"frames": CCTV1_FRAME_LIST})


@app.get("/api/cctv3/frame_list")
def cctv3_frame_list():
    """
    CCTV3 frame 목록:
    - CCTV3_IMG_DIR 안의 이미지 파일 basename 리스트를 반환
    """
    return jsonify({"frames": CCTV3_FRAME_LIST})



@app.get("/api/cctv2/frame_list")
def cctv2_frame_list():
    """명시적 CCTV2 frame 목록"""
    return jsonify({"frames": CCTV2_FRAME_LIST})



# ------------------------------------------
# CCTV1, CCTV3 카운트 단독 조회 (원하면 사용)
# ------------------------------------------
@app.get("/api/cctv1_count")
def cctv1_count():
    """
    N 프레임 배치 구조에서는 /api/frame_info 쪽에서 N프레임마다 on_count를 갱신한다.
    이 API는 현재 저장된 on_count만 별도로 보고 싶을 때 사용.
    """
    return jsonify({
        "on_count": PROCESS_STATE.get("on_count", 0),
        "passenger_count": PROCESS_STATE.get("passenger_count", 0),
    })


@app.get("/api/cctv3_count")
def cctv3_count():
    """
    마찬가지로, 현재 저장된 off_count만 별도로 보고 싶을 때 사용.
    """
    return jsonify({
        "off_count": PROCESS_STATE.get("off_count", 0),
        "passenger_count": PROCESS_STATE.get("passenger_count", 0),
    })



# ------------------------------------------
# CCTV1 이미지
# ------------------------------------------
@app.get("/api/cctv1_image")
def cctv1_image():
    """
    CCTV1 이미지 스트림:
    - cctv1_frame 또는 frame 쿼리로 basename 지정
      /api/cctv1_image?cctv1_frame=img_00010
    """
    cctv1_frame = request.args.get("cctv1_frame") or request.args.get("frame")
    if not cctv1_frame:
        return jsonify({"error": "cctv1_frame (or frame) query param required"}), 400

    # 🔥 확장자 후보를 돌면서 존재하는 파일 찾기
    img_path = None
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"):
        cand = os.path.join(CCTV1_IMG_DIR, cctv1_frame + ext)
        if os.path.exists(cand):
            img_path = cand
            break

    if img_path is None:
        return jsonify({"error": f"file not found for base '{cctv1_frame}'"}), 404

    img = cv2.imread(img_path)
    if img is None:
        return jsonify({"error": "fail to load image"}), 500

    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        return jsonify({"error": "encode error"}), 500

    return Response(buf.tobytes(), mimetype="image/jpeg")



# ------------------------------------------
# CCTV2 결과 JPEG (bbox + action label)
# ------------------------------------------
@app.get("/api/cctv2_image")
def cctv2_image():
    """
    CCTV2 행동 인식 + bbox 시각화
    - 기본 쿼리는 cctv2_frame 이지만, 기존 frame 쿼리도 fallback 지원
      /api/cctv2_image?cctv2_frame=000001
    """
    cctv2_frame = request.args.get("cctv2_frame") or request.args.get("frame")
    if not cctv2_frame:
        return jsonify({"error": "cctv2_frame (or frame) query param required"}), 400

    img_path = os.path.join(CCTV2_IMG_DIR, f"{cctv2_frame}.jpg")
    json_path = os.path.join(CCTV2_ANN_DIR, f"{cctv2_frame}.json")

    if not os.path.exists(img_path) or not os.path.exists(json_path):
        return jsonify({"error": "file not found"}), 404

    img = cv2.imread(img_path)
    if img is None:
        return jsonify({"error": "fail to load image"}), 500

    with open(json_path, "r", encoding="utf-8") as f:
        j = json.load(f)
    anns = j.get("annotations", [])

    for ann in anns:
        x1, y1, x2, y2 = ann["bbox"]
        pid = ann["id"]
        action = ann.get("action", "")
        label = f"{pid}: {action}"

        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)),
                      (0, 0, 255), 2)
        cv2.putText(img, label, (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        return jsonify({"error": "encode error"}), 500

    return Response(buf.tobytes(), mimetype="image/jpeg")


# ------------------------------------------
# CCTV3 이미지 (하차 카운팅용, 일단 원본만 제공)
# ------------------------------------------

@app.get("/api/cctv3_image")
def cctv3_image():
    cctv3_frame = request.args.get("cctv3_frame") or request.args.get("frame")
    if not cctv3_frame:
        return jsonify({"error": "cctv3_frame (or frame) query param required"}), 400

    img_path = None
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"):
        cand = os.path.join(CCTV3_IMG_DIR, cctv3_frame + ext)
        if os.path.exists(cand):
            img_path = cand
            break

    if img_path is None:
        return jsonify({"error": f"file not found for base '{cctv3_frame}'"}), 404

    img = cv2.imread(img_path)
    if img is None:
            return jsonify({"error": "fail to load image"}), 500

    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        return jsonify({"error": "encode error"}), 500

    return Response(buf.tobytes(), mimetype="image/jpeg")

'''
# 공통 헬퍼
def load_cctv3_img(basename):
    img_path = None
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"):
        cand = os.path.join(CCTV3_IMG_DIR, basename + ext)
        if os.path.exists(cand):
            img_path = cand
            break

    if img_path is None:
        return None

    img = cv2.imread(img_path)
    return img

@app.get("/api/cctv3_image")
def cctv3_image():
    cctv3_frame = request.args.get("cctv3_frame") or request.args.get("frame")
    if not cctv3_frame:
        return jsonify({"error": "cctv3_frame (or frame) query param required"}), 400

    img = load_cctv3_img(cctv3_frame)
    if img is None:
        return jsonify({"error": f"file not found for base '{cctv3_frame}'"}), 404

    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        return jsonify({"error": "encode error"}), 500

    return Response(buf.tobytes(), mimetype="image/jpeg")
'''


# ------------------------------------------
# 유틸: 이미지 좌표 -> BEV 셀
# ------------------------------------------
def img_pt_to_bev_cell(cx, cy):
    pt = np.array([cx, cy, 1.0], dtype=np.float32)
    Xb, Yb, W = H_img2bev @ pt
    Xb /= W
    Yb /= W
    Xb = float(np.clip(Xb, 0, BEV_W - 1))
    Yb = float(np.clip(Yb, 0, BEV_H - 1))

    cell_w = BEV_W / GRID_COLS
    cell_h = BEV_H / GRID_ROWS
    col = int(Xb / cell_w)
    row = int(Yb / cell_h)
    return max(0, min(GRID_ROWS - 1, row)), max(0, min(GRID_COLS - 1, col))


# ------------------------------------------
# /api/frame_info : N프레임마다 BEV + 승차/하차 카운트 업데이트
# ------------------------------------------
@app.get("/api/frame_info")
def frame_info():
    """
    CCTV2 타임라인 기반 프레임 정보:
    - 쿼리: cctv2_frame (기본) 또는 frame (호환)
    """
    cctv2_frame = request.args.get("cctv2_frame") or request.args.get("frame")
    if cctv2_frame is None:
        return jsonify({"error": "cctv2_frame (or frame) query param required"}), 400

    if cctv2_frame not in CCTV2_FRAME_INDEX:
        return jsonify({"error": f"Unknown cctv2_frame: {cctv2_frame}"}), 404

    idx = CCTV2_FRAME_INDEX[cctv2_frame]

    global PROCESS_STATE

    # 호출 횟수 증가
    PROCESS_STATE["step"] += 1
    step = PROCESS_STATE["step"]
    passenger_count = 0 # 초기값

    # 🔥 N_INTERVAL마다 한 번씩만 재계산
    need_recompute = (step % N_INTERVAL == 1)
    # (step == 1, N+1, 2N+1, ... 에서만 계산)
    
    
    num_cctv1 = len(CCTV1_FRAME_LIST)
    num_cctv3 = len(CCTV3_FRAME_LIST)
    
    if step == 1:
        json_path = os.path.join(CCTV2_ANN_DIR, f"{cctv2_frame}.json")
        if not os.path.exists(json_path):
            return jsonify({"error": f"Frame not found: {cctv2_frame}"}), 404

        with open(json_path, encoding="utf-8") as f:
            j = json.load(f)
        annotations = j.get("annotations", [])
        
        PROCESS_STATE["on_total"] = len(annotations)
        

    
    # -----------------------------
    # 1) CCTV2 기반 BEV + 위험행동
    # -----------------------------
    #if need_recompute:
    json_path = os.path.join(CCTV2_ANN_DIR, f"{cctv2_frame}.json")
    if not os.path.exists(json_path):
        return jsonify({"error": f"Frame not found: {cctv2_frame}"}), 404

    with open(json_path, encoding="utf-8") as f:
        j = json.load(f)
    annotations = j.get("annotations", [])
    cctv2_count = len(annotations)
    

    bev = [[0.0 for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]
    risk_actions = []

    for ann in annotations:
        action = ann.get("action", "")

        if action in DANGEROUS_ACTIONS:
            risk_actions.append({"id": ann["id"], "action": action})

        x1, y1, x2, y2 = ann["bbox"]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        row, col = img_pt_to_bev_cell(cx, y1)
        bev[row][col] += 1

    max_v = max((v for row in bev for v in row), default=1.0)
    if max_v > 0:
        bev = [[v / max_v for v in row] for row in bev]
        
    if need_recompute:
        # -----------------------------
        # 2) CCTV1 승차 카운트 (batch)
        # -----------------------------
        start1 = PROCESS_STATE["cctv1_next_idx"]
        #end1 = min(start1 + N_INTERVAL, num_cctv1)
        
        #start1 = max(PROCESS_STATE["cctv1_next_idx"], ON_TRIGGER_IDX_1)
        limit1 = min(idx, num_cctv1 - 1)
        end1   = min(start1 + N_INTERVAL, limit1 + 1)

        if start1 < end1:
            batch_names1 = CCTV1_FRAME_LIST[start1:end1]
            img_paths1 = [
                os.path.join(CCTV1_IMG_DIR, name + ".jpg")
                for name in batch_names1
            ]

            on_res = get_on_count_from_list(
                img_paths=img_paths1,
                model_path="yolo11n.pt",
                classes_to_count=[0],
            )
            on_batch = int(on_res.get("in_count", 0))
        else:
            on_batch = 0

        PROCESS_STATE["cctv1_next_idx"] = end1

        # -----------------------------
        # 3) CCTV3 하차 카운트 (batch)
        # -----------------------------
        start3 = PROCESS_STATE["cctv3_next_idx"]
        #start3 = max(PROCESS_STATE["cctv3_next_idx"], OFF_TRIGGER_IDX_3)
        limit3 = min(idx, num_cctv3 - 1)
        end3   = min(start3 + N_INTERVAL, limit3 + 1)

        if start3 < end3:
            batch_names3 = CCTV3_FRAME_LIST[start3:end3]
            img_paths3 = [
                os.path.join(CCTV3_IMG_DIR, name + ".jpg")
                for name in batch_names3
            ]

            off_res = get_off_count_from_list(
                img_paths=img_paths3,
                model_path="yolo11n.pt",
                classes_to_count=[0],
            )
            off_batch = int(off_res.get("out_count", 0))
        else:
            off_batch = 0

        PROCESS_STATE["cctv3_next_idx"] = end3

        
        '''
        start3 = PROCESS_STATE["cctv3_next_idx"]
        end3 = min(start3 + N_INTERVAL, num_cctv3)

        if start3 < end3:
            batch_names3 = CCTV3_FRAME_LIST[start3:end3]
            img_paths3 = [
                os.path.join(CCTV3_IMG_DIR, name + ".jpg")
                for name in batch_names3
            ]

            off_res = get_off_count_from_list(
                img_paths=img_paths3,
                model_path="yolo11n.pt",
                classes_to_count=[0],
            )
            # 함수에서 out_count / off_count 중 뭐를 쓰는지에 따라 맞춰줘
            off_batch = int(off_res.get("out_count", 0))
            
        else:
            off_batch = 0

        PROCESS_STATE["cctv3_next_idx"] = end3
        '''
        # -----------------------------
        # 4) 누적값 & 승객 수 업데이트
        # -----------------------------
        PROCESS_STATE["on_total"] += on_batch
        PROCESS_STATE["off_total"] += off_batch

        passenger_count = max(
            0,
            PROCESS_STATE["on_total"] - PROCESS_STATE["off_total"] + cctv2_count
        )

        # -----------------------------
        # 5) 상태 업데이트
        # -----------------------------
        PROCESS_STATE["last_idx"] = idx
        PROCESS_STATE["last_frame"] = cctv2_frame
        PROCESS_STATE["bev"] = bev
        PROCESS_STATE["risk_actions"] = risk_actions
        PROCESS_STATE["on_count"] = PROCESS_STATE["on_total"]
        PROCESS_STATE["off_count"] = PROCESS_STATE["off_total"]
        PROCESS_STATE["passenger_count"] = passenger_count
        
    # 항상 마지막 계산 결과(캐시)를 기반으로 응답
    seat_count = 13
    passenger_count = PROCESS_STATE["passenger_count"]
    congestion_level = min(5, int(passenger_count / seat_count * 5)) if seat_count > 0 else 0

    return jsonify({
        "passenger_count": passenger_count,             # 현재 버스 안 사람 수 (승차 - 하차)
        "on_count": PROCESS_STATE["on_count"],          # 전체 누적 승차 인원 (CCTV1)
        "off_count": PROCESS_STATE["off_count"],        # 전체 누적 하차 인원 (CCTV3)
        "congestion_level": congestion_level,
        "bev": PROCESS_STATE["bev"],
        "risk_actions": PROCESS_STATE["risk_actions"],
        "last_processed_frame": PROCESS_STATE["last_frame"],
        "last_processed_idx": PROCESS_STATE["last_idx"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
