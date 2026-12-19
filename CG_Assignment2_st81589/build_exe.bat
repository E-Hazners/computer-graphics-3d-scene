@echo off
REM Builds CG_Assignment2.exe (Windows). Run from this folder.
python -m pip install -r requirements.txt pyinstaller
python make_textures.py
pyinstaller --noconfirm --onefile --name CG_Assignment2 --collect-all imgui_bundle --collect-all glfw --collect-submodules OpenGL --exclude-module pkg_resources --exclude-module cv2 --exclude-module scipy --exclude-module matplotlib --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide6 --exclude-module tkinter --exclude-module pandas --exclude-module IPython main.py
copy /Y scene.json dist\
xcopy /E /I /Y textures dist\textures
echo.
echo Done: dist\CG_Assignment2.exe (keep scene.json and textures\ next to it)
pause
