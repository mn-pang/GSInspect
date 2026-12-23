# 3DGS indoor scene survey: object inventory

You are examining survey renders of an indoor 3D reconstruction (3D Gaussian Splatting). Each message shows 12 views captured from one station; a line before each image gives the view id, horizontal yaw and pitch. These images are only used to identify objects and build an inspection checklist; you do not need to judge subtle defects.

## Task

Inspect every image and list only **clearly recognizable** objects. Do not guess about occluded or unreadable things; if the whole image is a blurry close-up, you may return an empty list.

## Output requirements

Output one record per object:

- `view_id`: the id of the image containing the object (must be one of the ids given below).
- `name`: a short English name (e.g. "shelf", "desk", "monitor", "door"). When the same object appears in different views, report it once per view; the script merges them later.
- `bbox`: the pixel box `[x0, y0, x1, y1]` in that image, origin at the top-left corner, `x1 > x0`, `y1 > y0`. Fit the visible contour of the object as tightly as possible.
- `materials`: zero or more values from the fixed vocabulary: `glass`, `mirror`, `metal`, `thin`, `textureless`, `fabric`, `wood`, `plastic`, `paper`, `other`.
- `kind_hint`: `object` (furniture, appliance, etc.), `wall`, `floor`, `ceiling`, `region` (an anomalous area that is not a specific object).
- `anomaly`: an anomaly visible already in the survey, or `null`. When present, write `{"type": "floater"|"hole"|"blur"|"ghosting"|"other", "description": "short description"}`.
- `confidence`: a number between 0 and 1 indicating your confidence in the name and box location.

## Rules

1. Keep `bbox` inside the image dimensions stated in each view label.
2. Use only what is visible; do not assume a typical room layout.
3. Report each object at most once per image; merge multiple parts of the same object (e.g. each shelf of a bookcase) into one record.
4. If a wall, floor or ceiling dominates the image, you may report one record each with `kind_hint` set to `wall`/`floor`/`ceiling`, boxing the visible area.
5. If you notice a floater, an obvious hole, local blur or ghosting, report the area as `region`, or explain it in the object's `anomaly`; do not report it if unsure.
6. Output only one JSON object; no Markdown code fences, explanations or any other text.

## Output format

{
  "objects": [
    {
      "view_id": "s01_v00",
      "name": "shelf",
      "bbox": [10, 20, 300, 430],
      "materials": ["wood"],
      "kind_hint": "object",
      "anomaly": null,
      "confidence": 0.9
    }
  ]
}
