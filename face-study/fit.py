from pathlib import Path
import cv2
import json
import numpy as np
import mediapipe as mp
root=Path(__file__).resolve().parent
photo=cv2.imread(str(root.parent/'face-studio/public/portrait.jpg'))
h,w=photo.shape[:2]
with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,max_num_faces=1) as model:
    result=model.process(cv2.cvtColor(photo,cv2.COLOR_BGR2RGB))
p=np.array([[v.x*w,v.y*h,-v.z*w] for v in result.multi_face_landmarks[0].landmark])
np.save(root/'points.npy',p)
for eye in [(33,133,468,469,470,471,472,159,145),(362,263,473,474,475,476,477,386,374)]:
    print([(v,p[v].round(1).tolist()) for v in eye])
