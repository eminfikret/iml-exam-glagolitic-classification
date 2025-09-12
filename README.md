# Introduction to Machine Learning Exam: Glagolitic Script Classification
**Authors:** Evert Duipmans, Folkert van Vliet and Marcel Beekveld<br>
**Date:** 12-09-2025

Goal of the project is to write a Glagolitic script recognizer using Scikit-Image and Scikit-Learn. The additional packages that you need are Python 3.9 (or higher), Jupyter, NumPy, Pandas, Matplotlib, Pickle, Joblib and optionally Seaborn. If you want to use other packages, please discuss with your course teacher.

## Folders
This folder contains several subfolders, each with a specific goal. Please maintain this structure!

- **/**: the root folder should contain your report as a pdf file.
- **classifiers**: this folder contains your exported classifiers (including your final model).
    - Export each classifier using joblib or pickle.
- **dataset-images**: this folder should contain all the images of the dataset. Each image is 128x128 pixels and represents one Glagolitic symbol.
- **dataset-numpy**: this is the folder where you store your feature vectors (using joblib or pickle).
- **homework**: this folder contains your homework for week 2, 3 and 4.
- **notebooks**: this folder contains all of your notebooks.
    - Make sure that your notebook names are numbered as described in the assignment description.
    - Make sure that the author name and student number is present at the top of the notebook.
    - Notebooks are considered a combination of documentation and code. Use Markdown to document nontrivial steps.
- **webserver**: this folder contains the implementation of a REST API.
	- You should implement the scripts in your notebooks into classes that can be used by the Flask server to classify images.
	- See the README in this folder for more details.

*Please note: we recommend you to only store code in the repository (and all images, exported models, exported datasets on your local machine), otherwise the repositories will become [very large](https://vegeta2102.medium.com/why-you-should-not-push-binary-files-to-git-and-what-to-do-if-you-do-29f34692cef0). Therefore we have included a rather strict `.gitignore` file. In the end you have to submit your work in a zip-file on BrightSpace. Make sure the exported models are then present in the corresponding folders).*