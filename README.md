# Face motion studies

An experimental photo-based 3D face rig and the motion tests created during exploration.

## Contents

- face-study/ contains the face fitting, multi-view texture baking, scan fitting, and rendering scripts plus their intermediate data.
- face-studio/ contains the local portrait-control prototype and its sample portrait.
- shared/ contains the exported MP4 studies, 3D masks, texture atlas, and standalone HTML demo.
- face-studio/assets/ contains copies of the rendered studies used during the prototype.
- generated_images/ contains generated visual references.

The prototype scan is the Lee Perry-Smith head scan from the three.js examples, attributed to Lee Perry-Smith / Infinite-Realities. The demo portrait and side-view references were recreated/generated for experimentation. The outputs are exploratory and still show visible fitting limitations at some angles.

## Python dependencies

The fitting scripts were created with Python 3.12 and use numpy, scipy, opencv-python, and mediapipe.

face-study/raster.c is compiled as raster.so by the working environment. Rebuild it on another machine with: gcc -O3 -shared -fPIC raster.c -o raster.so -lm.

The scripts write rendered output into a sibling shared/ directory. face-study/ and shared/ are arranged to preserve that layout.
