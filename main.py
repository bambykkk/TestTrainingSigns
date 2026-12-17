#Соколов Илья ПИ-2
from ultralytics import YOLO

model = YOLO("best.pt")


metrics = model.val(data='data.yaml',split='val')
print("P ",metrics.box.mp)
print("R ",metrics.box.mr)
print("map50 ",metrics.box.map50)
print("mAP50-95 ",metrics.box.map)

results = model("images/", save=True, verbose=False)
print(f"Обработано изображений: {len(results)}")
for r in results:
    print(f"  {r.path}: {len(r.boxes)} объектов")