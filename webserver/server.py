import uuid, os

from flask_cors import CORS
from flask import Flask, json, request

from classes.model import GlagoliticModel


api = Flask(__name__, static_url_path='')
# Enable CORS for this application (accessible from all domains)
CORS(api)
model = GlagoliticModel() 

@api.route('/')
def root():
  return api.send_static_file('index.html')

# Please implement the route below:
@api.route('/classify', methods=['GET', 'POST'])
def classify_sample():
  # Get the uploaded image and save to temporary file
  image = request.files.get('image')
  temp_file = 'temp/{}.png'.format(uuid.uuid4())
  image.save(temp_file)

  ########################################################################
  ## Your logic here (please use classes to keep the server.py file clean)
  ## Path of file is in variable `temp_file
  ########################################################################

  try:
      # Use your ML model to classify
      result = model.predict_image(temp_file)
  except Exception as e:
      print(f"Error during classification: {e}")
      result = json.dumps({"error": "Failed to process image"})
  
  # Delete the temporary file
  if os.path.exists(temp_file):
    os.remove(temp_file)

  # Return JSON object with label and accuracy
  return result

if __name__ == '__main__':
  api.run()