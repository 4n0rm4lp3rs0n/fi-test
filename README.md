record path:

- nasbench101: https://storage.googleapis.com/nasbench/nasbench_full.tfrecord
- nasbench201: https://drive.google.com/file/d/16Y0UwGisiouVRxW-W5hEtbxmcHw_0hF_/view

put all records in a folder and name it datas

Ensure that you have python version 3.7 (NASBENCH101's environment)

create venv: py -3.7 -m venv venv37

then in cmd: venv37/Scripts/activate.bat

pip install -r requirements.txt

pip install -e .

NOT RECOMMENDED to run it on Antigravity (fck Jedi)