
from __future__ import annotations
import os
import glob
import cv2

from collections import defaultdict
from typing import Any

from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults
from ultralytics.utils.plotting import colors


class MyObjectCounter(BaseSolution):
    """
    A class to manage the counting of objects in a real-time video stream based on their tracks.

    This class extends the BaseSolution class and provides functionality for counting objects moving in and out of a
    specified region in a video stream. It supports both polygonal and linear regions for counting.

    Attributes:
        in_count (int): Counter for objects moving inward.
        out_count (int): Counter for objects moving outward.
        counted_ids (list[int]): List of IDs of objects that have been counted.
        classwise_counts (dict[str, dict[str, int]]): Dictionary for counts, categorized by object class.
        region_initialized (bool): Flag indicating whether the counting region has been initialized.
        show_in (bool): Flag to control display of inward count.
        show_out (bool): Flag to control display of outward count.
        margin (int): Margin for background rectangle size to display counts properly.

    Methods:
        count_objects: Count objects within a polygonal or linear region based on their tracks.
        display_counts: Display object counts on the frame.
        process: Process input data and update counts.

    Examples:
        >>> counter = ObjectCounter()
        >>> frame = cv2.imread("frame.jpg")
        >>> results = counter.process(frame)
        >>> print(f"Inward count: {counter.in_count}, Outward count: {counter.out_count}")
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the ObjectCounter class for real-time object counting in video streams."""
        super().__init__(**kwargs)

        self.in_count = 0  # Counter for objects moving inward
        self.out_count = 0  # Counter for objects moving outward
        self.counted_ids = []  # List of IDs of objects that have been counted
        self.classwise_count = defaultdict(lambda: {"IN": 0, "OUT": 0})  # Dictionary for counts, categorized by class
        self.region_initialized = False  # Flag indicating whether the region has been initialized

        self.show_in = self.CFG["show_in"]
        self.show_out = self.CFG["show_out"]
        self.margin = self.line_width * 2  # Scales the background rectangle size to display counts properly

    def count_objects(
        self,
        current_centroid: tuple[float, float],
        track_id: int,
        prev_position: tuple[float, float] | None,
        cls: int,
    ) -> None:
        """
        Count objects within a polygonal or linear region based on their tracks.

        Args:
            current_centroid (tuple[float, float]): Current centroid coordinates (x, y) in the current frame.
            track_id (int): Unique identifier for the tracked object.
            prev_position (tuple[float, float], optional): Last frame position coordinates (x, y) of the track.
            cls (int): Class index for classwise count updates.

        Examples:
            >>> counter = ObjectCounter()
            >>> track_line = {1: [100, 200], 2: [110, 210], 3: [120, 220]}
            >>> box = [130, 230, 150, 250]
            >>> track_id_num = 1
            >>> previous_position = (120, 220)
            >>> class_to_count = 0  # In COCO model, class 0 = person
            >>> counter.count_objects((140, 240), track_id_num, previous_position, class_to_count)
        """
        if prev_position is None or track_id in self.counted_ids:
            return
        
        if len(self.region) == 2:  # Linear region (defined as a line segment)
            if self.r_s.intersects(self.LineString([prev_position, current_centroid])):
                # Determine orientation of the region (vertical or horizontal)
                if abs(self.region[0][0] - self.region[1][0]) < abs(self.region[0][1] - self.region[1][1]):
                    # Vertical region: Compare x-coordinates to determine direction
                    if current_centroid[0] > prev_position[0]:  # Moving right
                        self.in_count += 1
                        self.classwise_count[self.names[cls]]["IN"] += 1
                    else:  # Moving left
                        self.out_count += 1
                        self.classwise_count[self.names[cls]]["OUT"] += 1
                # Horizontal region: Compare y-coordinates to determine direction
                elif current_centroid[1] > prev_position[1]:  # Moving downward
                    self.in_count += 1
                    self.classwise_count[self.names[cls]]["IN"] += 1
                else:  # Moving upward
                    self.out_count += 1
                    self.classwise_count[self.names[cls]]["OUT"] += 1
                self.counted_ids.append(track_id)

        elif len(self.region) > 2:  # Polygonal region
            if self.r_s.contains(self.Point(current_centroid)):
                # Determine motion direction for vertical or horizontal polygons
                region_width = max(p[0] for p in self.region) - min(p[0] for p in self.region)
                region_height = max(p[1] for p in self.region) - min(p[1] for p in self.region)

                if (
                    region_width < region_height
                    and current_centroid[0] > prev_position[0]
                    or region_width >= region_height
                    and current_centroid[1] > prev_position[1]
                ):  # Moving right or downward
                    self.in_count += 1
                    self.classwise_count[self.names[cls]]["IN"] += 1
                else:  # Moving left or upward
                    self.out_count += 1
                    self.classwise_count[self.names[cls]]["OUT"] += 1
                self.counted_ids.append(track_id)

    def display_counts(self, plot_im) -> None:
        """
        Display object counts on the input image or frame.

        Args:
            plot_im (np.ndarray): The image or frame to display counts on.

        Examples:
            >>> counter = ObjectCounter()
            >>> frame = cv2.imread("image.jpg")
            >>> counter.display_counts(frame)
        """
        labels_dict = {
            str.capitalize(key): f"{'IN ' + str(value['IN']) if self.show_in else ''} "
            f"{'OUT ' + str(value['OUT']) if self.show_out else ''}".strip()
            for key, value in self.classwise_count.items()
            if value["IN"] != 0 or value["OUT"] != 0 and (self.show_in or self.show_out)
        }
        if labels_dict:
            self.annotator.display_analytics(plot_im, labels_dict, (104, 31, 17), (255, 255, 255), self.margin)

    def store_tracking_history(self, track_id: int, box) -> None:
        """
        Store the tracking history of an object with a custom reference point.
        Here: TOP-CENTER of the bounding box instead of centroid.
        """
        x1, y1, x2, y2 = box[:4]

        # 원하는 기준점 정의
        cx = (x1 + x2) / 2
        cy = y1  # 상단 중심점
        custom_point =  (int(x1), int(y1)) # 좌상단 #(int(cx), int(cy)) # 상단 중심점

        # Store tracking history
        self.track_line = self.track_history[track_id]
        self.track_line.append(custom_point)

        # 길이 제한 (30 유지)
        if len(self.track_line) > 30:
            self.track_line.pop(0)


    def process(self, im0) -> SolutionResults:
        """
        Process input data (frames or object tracks) and update object counts.

        This method initializes the counting region, extracts tracks, draws bounding boxes and regions, updates
        object counts, and displays the results on the input image.

        Args:
            im0 (np.ndarray): The input image or frame to be processed.

        Returns:
            (SolutionResults): Contains processed image `im0`, 'in_count' (int, count of objects entering the region),
                'out_count' (int, count of objects exiting the region), 'classwise_count' (dict, per-class object count),
                and 'total_tracks' (int, total number of tracked objects).

        Examples:
            >>> counter = ObjectCounter()
            >>> frame = cv2.imread("path/to/image.jpg")
            >>> results = counter.process(frame)
        """
        if not self.region_initialized:
            self.initialize_region()
            self.region_initialized = True

        self.extract_tracks(im0)  # Extract tracks
        self.annotator = SolutionAnnotator(im0, line_width=self.line_width)  # Initialize annotator

        self.annotator.draw_region(
            reg_pts=self.region, color=(104, 0, 123), thickness=self.line_width * 2
        )  # Draw region

        # Iterate over bounding boxes, track ids and classes index
        for box, track_id, cls, conf in zip(self.boxes, self.track_ids, self.clss, self.confs):
            # Draw bounding box and counting region
            self.annotator.box_label(box, label=self.adjust_box_label(cls, conf, track_id), color=colors(cls, True))
            self.store_tracking_history(track_id, box)  # Store track history

            # Store previous position of track for object counting
            prev_position = None
            if len(self.track_history[track_id]) > 1:
                prev_position = self.track_history[track_id][-2]
            self.count_objects(self.track_history[track_id][-1], track_id, prev_position, cls)  # object counting

        plot_im = self.annotator.result()
        self.display_counts(plot_im)  # Display the counts on the frame
        self.display_output(plot_im)  # Display output with base class function

        # Return SolutionResults
        return SolutionResults(
            plot_im=plot_im,
            in_count=self.in_count,
            out_count=self.out_count,
            classwise_count=dict(self.classwise_count),
            total_tracks=len(self.track_ids),
        )


# 승차 카운트: CCTV1 이미지 폴더를 순회하며 누적 IN/OUT 계산
def get_on_count(folder_path, model_path="yolo11n.pt", classes_to_count=[0], fps=5):
    """
    folder_path 안의 이미지들을 시간 순서대로 읽어서 승차(in_count) 누적을 반환.
    return: dict {in_count, out_count, total_tracks}
    """

    img_files = sorted(
        glob.glob(os.path.join(folder_path, "*.jpg")) +
        glob.glob(os.path.join(folder_path, "*.png"))
    )
    if len(img_files) == 0:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # 첫 프레임으로 region 설정 (너가 쓰던 라인 그대로 유지)
    first = cv2.imread(img_files[0])
    if first is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    line_points = [(800, 100), (800, 1000)]
    counter = solutions.ObjectCounter(
        show=False,
        region=line_points,
        model=model_path,
        classes=classes_to_count
    )

    results = None
    for fp in img_files:
        im0 = cv2.imread(fp)
        if im0 is None:
            continue
        results = counter(im0)  # 내부적으로 누적됨

    if results is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # solutions.ObjectCounter 결과 형식에 맞춰 추출
    return {
        "in_count": int(results.in_count),
        "out_count": int(results.out_count),
        "total_tracks": int(results.total_tracks),
    }


# 승차 카운트: CCTV1 이미지 폴더를 순회하며 누적 IN/OUT 계산
def get_off_count(folder_path, model_path="yolo11n.pt", classes_to_count=[0], fps=5):
    """
    folder_path 안의 이미지들을 시간 순서대로 읽어서 승차(in_count) 누적을 반환.
    return: dict {in_count, out_count, total_tracks}
    """

    img_files = sorted(
        glob.glob(os.path.join(folder_path, "*.jpg")) +
        glob.glob(os.path.join(folder_path, "*.png"))
    )
    if len(img_files) == 0:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # 첫 프레임으로 region 설정 (너가 쓰던 라인 그대로 유지)
    first = cv2.imread(img_files[0])
    if first is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # 좌상단, 우상단, 우하단, 좌하단
    polygon_points = [(100, 400), (500, 150), (580, 450), (220, 700)] # for 424C, 485C
    counter = solutions.ObjectCounter(
        show=False,
        region=polygon_points,
        model=model_path,
        classes=classes_to_count
    )

    results = None
    for fp in img_files:
        im0 = cv2.imread(fp)
        if im0 is None:
            continue
        results = counter(im0)  # 내부적으로 누적됨

    if results is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # solutions.ObjectCounter 결과 형식에 맞춰 추출
    return {
        "in_count": int(results.in_count),
        "out_count": int(results.out_count),
        "total_tracks": int(results.total_tracks),
    }


def get_on_count_from_list(img_paths, model_path="yolo11n.pt", classes_to_count=[0]):
    """
    img_paths: YOLO로 처리할 이미지 파일 경로 리스트
    return: dict {in_count, out_count, total_tracks}
    """
    if not img_paths:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # 첫 프레임으로 region 설정
    first = cv2.imread(img_paths[0])
    if first is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    line_points = [(800, 100), (800, 1000)]

    counter = MyObjectCounter(
        show=False,
        region=line_points,
        model=model_path,
        classes=classes_to_count,
    )

    results = None
    for fp in img_paths:
        im0 = cv2.imread(fp)
        if im0 is None:
            continue
        results = counter(im0)

    if results is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    return {
        "in_count": int(results.in_count),
        "out_count": int(results.out_count),
        "total_tracks": int(results.total_tracks),
    }


def get_off_count_from_list(img_paths, model_path="yolo11n.pt", classes_to_count=[0]):
    """
    img_paths: YOLO로 처리할 이미지 파일 경로 리스트
    return: dict {in_count, out_count, total_tracks}
    """
    
    if not img_paths:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    # 첫 프레임으로 region 설정
    first = cv2.imread(img_paths[0])
    if first is None:
       return {"in_count": 0, "out_count": 0, "total_tracks": 0}
    
    # 좌상단, 우상단, 우하단, 좌하단
    polygon_points = [(100, 400), (500, 150), (580, 450), (220, 700)] # for 424C, 485C
    counter = MyObjectCounter(
        show=False,
        region=polygon_points,
        model=model_path,
        classes=classes_to_count,
    )

    results = None
    for fp in img_paths:
        im0 = cv2.imread(fp)
        if im0 is None:
            continue
        results = counter(im0)

    print("off !!!")
    print('in = ', results.in_count)
    print('out = ', results.out_count)
    if results is None:
        return {"in_count": 0, "out_count": 0, "total_tracks": 0}

    return {
        "in_count": int(results.in_count),
        "out_count": int(results.out_count),
        "total_tracks": int(results.total_tracks),
    }