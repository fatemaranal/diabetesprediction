import numpy as np
import pickle
import os
model_path=os.path.join(os.path.dirname(__file__),"trained_model.sav")

loaded_model=pickle.load(open(model_path,'rb'))
input_data=(4,110,92,0,0,37.6,0.191,30)
input_data_as_numpy_array=np.asarray(input_data)
input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)


prediction=loaded_model.predict(input_data_reshaped)
if(prediction[0]==0):
  print('the person is nondiabetic')
else:
  print('the person is diabetic')  
