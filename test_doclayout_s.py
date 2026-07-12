# model path: /Users/chenlj/.paddlex/official_models/PP-DocLayout-S
from paddleocr import LayoutDetection

model = LayoutDetection(model_name="PP-DocLayout-S")
output = model.predict("/Users/chenlj/projects/Competition2/9EC7E116-F199-4DF9-88B2-25FAA120B371.png", batch_size=1, layout_nms=True)
for res in output:
    res.print()
    res.save_to_img(save_path="./output/")
    res.save_to_json(save_path="./output/res.json")

