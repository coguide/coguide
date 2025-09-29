import os
import json
import cv2
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

def extract_json_objects(text):
    objects = []
    brace_level = 0
    start_idx = None
    for idx, char in enumerate(text):
        if char == '{':
            if brace_level == 0:
                start_idx = idx
            brace_level += 1
        elif char == '}':
            brace_level -= 1
            if brace_level == 0 and start_idx is not None:
                obj_str = text[start_idx:idx + 1]
                try:
                    obj = json.loads(obj_str)
                    objects.append(obj)
                except json.JSONDecodeError:
                    continue
    return objects


def expand_polygon(vertices, expansion=2):
    xs = [v["x"] for v in vertices]
    ys = [v["y"] for v in vertices]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = max_x - min_x
    height = max_y - min_y

    if width < height:
        min_x -= expansion
        max_x += expansion
    else:
        min_y -= expansion
        max_y += expansion

    return [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]


def remove_nested_boxes(boxes):
    kept = []
    for i, (x1, y1, w1, h1) in enumerate(boxes):
        inside = False
        for j, (x2, y2, w2, h2) in enumerate(boxes):
            if i == j:
                continue
            if x1 >= x2 and y1 >= y2 and (x1 + w1) <= (x2 + w2) and (y1 + h1) <= (y2 + h2):
                inside = True
                break
        if not inside:
            kept.append((x1, y1, w1, h1))
    return kept


def find_individual_floorplans(image):
    _, binary = cv2.threshold(image, 200, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    bounding_boxes = []
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area > 1000:
            bounding_boxes.append((x, y, w, h))

    final_boxes = remove_nested_boxes(bounding_boxes)

    boxed_image = image.copy()
    for (x, y, w, h) in final_boxes:
        cv2.rectangle(boxed_image, (x, y), (x + w, y + h), (127,), 3)

    return boxed_image, final_boxes


def is_outer_door_via_line_check(door_polygon, floorplan_image, bounding_box):
    # Check if we can draw a straight line from the polygon to the outer bounding box. 
    # If yes, we call it an outer door. 
    
    x, y, w, h = bounding_box
    img_h, img_w = floorplan_image.shape

    center_x = int(np.mean(door_polygon[:, 0]))
    center_y = int(np.mean(door_polygon[:, 1]))

    targets = [
        (x, center_y),
        (x + w, center_y),
        (center_x, y),
        (center_x, y + h)
    ]

    for tx, ty in targets:
        line_points = list(zip(
            np.linspace(center_x, tx, num=1000, dtype=int),
            np.linspace(center_y, ty, num=1000, dtype=int)
        ))
        clear_path = True
        for px, py in line_points:
            if 0 <= px < img_w and 0 <= py < img_h:
                if floorplan_image[py, px] < 100:
                    clear_path = False
                    break
        if clear_path:
            return True
    return False

def process_entry(args):
    entry, output_dir = args
    image_name = os.path.splitext(os.path.basename(entry["source-ref"]))[0]
    try:
        image_props = entry['annotations']['Room']['LFR2V-Room-Veri']['annotationsFromAllWorkers'][0] \
                            ['annotationData']['content']['crowd-semantic-segmentation']['inputImageProperties']
        width = image_props['width']
        height = image_props['height']
    except KeyError:
        return [f"Skipping {image_name} — missing inputImageProperties."]

    img = np.ones((height, width), dtype=np.uint8) * 255

    try:
        wall_polygons = entry['annotations']['Wall']['LFR2V-Wall-Veri']['annotationsFromAllWorkers'][0] \
                            ['annotationData']['content']['annotatedResult']['polygons']
        for poly in wall_polygons:
            if poly.get("label") == "wall":
                pts = [(v["x"], v["y"]) for v in poly["vertices"]]
                cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (0,))
    except KeyError:
        return [f"Skipping {image_name} — missing wall annotations."]

    boxed_image, bounding_boxes = find_individual_floorplans(img)

    if len(bounding_boxes) == 0:
        return [f"Skipping {image_name} — no bounding boxes found."]

    try:
        door_polygons = entry['annotations']['DOW']['LFR2V-DOW-Veri']['annotationsFromAllWorkers'][0] \
                            ['annotationData']['content']['annotatedResult']['polygons']
    except KeyError:
        return [f"Skipping {image_name} — missing door annotations."]

    saved_images = []
    for idx, bounding_box in enumerate(bounding_boxes):
        floorplan_copy = boxed_image.copy()

        for poly in door_polygons:
            if poly.get("label") in {"door", "hinged door", "sliding door"}:
                
                # brute force: first remove all doors
                expanded     = expand_polygon(poly["vertices"], expansion=2)
                expanded_arr = np.array(expanded, dtype=np.int32)
                cv2.fillPoly(floorplan_copy, [expanded_arr], (255,))

                # check if door is an outer door
                is_outer = is_outer_door_via_line_check(expanded_arr, floorplan_copy, bounding_box)

                # put back doors that are outer doors
                expanded     = expand_polygon(poly["vertices"], expansion=0)
                expanded_arr = np.array(expanded, dtype=np.int32)
                
                if is_outer:
                    cv2.fillPoly(floorplan_copy, [expanded_arr], (0,))
                else:
                    cv2.fillPoly(floorplan_copy, [expanded_arr], (255,))

        x, y, w, h = bounding_box
        cropped_floorplan = floorplan_copy[y:y+h, x:x+w]

        output_path = os.path.join(output_dir, f"{image_name}_box{idx}.png")
        cv2.imwrite(output_path, cropped_floorplan)
        saved_images.append(f"Saved: {output_path}")

    return saved_images

def create_floorplan_from_json(json_path, output_dir, num_workers=None):
    os.makedirs(output_dir, exist_ok=True)
    with open(json_path, "r") as f:
        content = f.read()
    annotations = extract_json_objects(content)

    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)

    args_list = [(entry, output_dir) for entry in annotations]

    with Pool(processes=num_workers) as pool:
        results = list(tqdm(pool.imap(process_entry, args_list), total=len(args_list), desc="Processing floorplans"))

    for res_list in results:
        if isinstance(res_list, list):
            for res in res_list:
                print(res)
        else:
            print(res_list)

# Run main code
json_path = "./data/ProductionHomes/trainset_v_5_04-10-2025.json"
output_dir = "./data/ProductionHomes/Floorplans_demarcated_5"
create_floorplan_from_json(json_path, output_dir, num_workers=None)
