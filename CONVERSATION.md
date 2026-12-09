# Project conversation record

This is a concise project record based on the discussion. It is a summary, not a verbatim transcript.

## Goal

Explore an affordable way to animate a photographed face by fitting it to a 3D head. The face should retain its identity and smile while the head turns, the eyes move, or an expression changes. The user emphasized that the result should behave like a fitted digital mask or garment: it should cover the 3D face as one coherent surface, not look like image pieces pasted onto a moving head.

## Ideas discussed

- A 3D head mesh provides the shape. The photographed skin is mapped to the mesh once so it moves with the geometry.
- Matching front and profile views can estimate the nose, jaw, cheek, and ear depth.
- A consistent skin texture does not by itself guarantee realistic motion. The mesh, eye and mouth openings, ears, hairline, and deformation all need to fit.
- Eyes and eyelids need suitable geometry and controls. Head turns should happen at the neck while the body remains steady.
- The requested initial scope was face movement and head turns, with the smile held constant. Voice and script generation were out of scope.
- The user preferred discussing the approach before implementation and asked not to build a full app yet.

## Prototype sequence

The work produced a local portrait-control prototype, multiple short MP4 motion studies, texture atlases, and GLB head models. Iterations explored:

1. Moving facial landmarks and shallow portrait warps.
2. Fitting a generic scanned head to portrait landmarks.
3. Mapping a baked texture from front and generated side references onto a single mesh.
4. Modeling ear depth and a separate hair surface.
5. A gray untextured head-turn preview.
6. A fitted GLB with skin material, neck-turn animation, and brow shape controls.

The user pointed out visible image seams, pasted-looking ears and hair, and a prior clip that rotated the entire bust instead of turning the head. Those are important limitations of the experiments. The later model included a head joint and a stationary body joint.

## Source and asset notes

- The portrait and side-view references used in the experiments were recreated or generated for the prototype. They should not be described as the user's original photographs.
- The base scan is the Lee Perry-Smith head scan from the three.js examples, attributed in the project README.
- Outputs remain experimental. Hair depth, side surfaces, and likeness to the original reference profiles have not been fully validated.
- The user asked to preserve the scripts, intermediate data, images, models, and rendered clips in the public GitHub repository makebrehman/facelift.

See the README and the face-study/, face-studio/, and shared/ folders for the files.
