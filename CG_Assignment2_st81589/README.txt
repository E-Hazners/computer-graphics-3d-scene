Computer Graphics - Practical Assignment 2 (3D scene)
Edvards Hazners, st81589

Run from source (Python 3.10+):
    pip install -r requirements.txt
    python make_textures.py      (creates textures/ - already included)
    python main.py

Run the executable:
    CG_Assignment2.exe  (scene.json and the textures folder must be next to it)

Build the executable yourself (Windows):  build_exe.bat

Files:
    main.py           application, input handling, picking, GUI
    renderer.py       OpenGL 3.3 core renderer and GLSL shaders
    scene.py          scene, objects, lights, camera, animation
    geometry.py       parametric curved surfaces -> triangle meshes
    transforms.py     4x4 transformation and projection matrices
    make_textures.py  procedural texture generator
    scene.json        data file describing objects, materials, lights, camera
Press H in the program for the full list of controls.
