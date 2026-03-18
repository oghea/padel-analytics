# Padel Analytics
![padel analytics](https://github.com/user-attachments/assets/f66e6141-6ad7-48ca-b363-f539af0782ca)

This repository applies computer vision techniques to extract valuable insights from a padel game recording like:
- Position and velocity of each player;
- Position and velocity of the ball;
- 2D game projection;
- Heatmaps;
- Ball velocity associated with distinct strokes;
- Player error rate.

To do so, several computer vision models where trained in order to:
1. Track the position of each individual players;
2. Players pose estimation with 13 degrees of freedom;
3. Players pose classification (e.g. backhand/forehand volley, bandeja, topspin smash, etc);
4. Predict ball hits.

The goal of this project is to provide precise and robust analytics using only a padel game recording. This implementation can be used to:
1. Upgrade live broadcasts providing interesting data to be shared with the audience or to be stored in a database for future analysis;
2. Generate precious insights to be used by padel coachs or players to enhance their path of continuous improvement.

# Setup
#### 1. Clone this repository.
#### 2. Run the automated setup script.
This script will instantly create a Python virtual environment (`venv`), install all requirements, set up directory structures (`weights/`, `examples/videos/`), and download a sample video.
```bash
chmod +x setup.sh
./setup.sh
```
#### 3. Download weights.
The script attempts to download the weights automatically. However, if Google Drive blocks the script download, you must manually download the model weights here: [Google Drive link](https://drive.google.com/drive/folders/1joO7w1Am7B418SIqGBq90YipQl81FMzh?usp=drive_link). 
Place the compiled `.pt` downloaded files inside their newly created respective folders inside the `./weights/` directory (e.g., `./weights/players_detection/yolov8m.pt`).

# Inference
Before running inference or the dashboard, **always ensure your virtual environment is active**:
```bash
source venv/bin/activate
```

#### Run Web Dashboard (Recommended)
You can launch an interactive UI to upload videos and analyze data:
```bash
streamlit run app.py
```

#### Run CLI Mode
At the root of this repo, edit the file `config.py` accordingly and run:
```bash
python main.py
```
#### VRAM requirements
Using the default batch sizes one will need to have at least 8GB of VRAM. Reduce batch sizes editing the config.py file according to your needs. 
#### Implementation details
Currently this implementation assumes a fixed camera setup. As a result, a UI for selecting court keypoints will pop up asking you to select 12 unique court keypoints that are further used for homographic computations.

#### Keypoints selection
When the window pops up, you **must** click the 12 points in numerical order (from 1 to 12) exactly as shown in this diagram, before pressing any key to exit:

```text
       11 -------------------- 12
        |                       |
        8 ----------- 9 --------10
        |            |          |
        |            |          |
        |            |          |
        6 ---------------------- 7
        |            |          |
        |            |          |
        |            |          |
        3 ----------- 4 -------- 5
        |                       |
        1 ---------------------- 2
```
* **1, 2**: The bottom outer corners of the court.
* **3, 5**: The bottom service line corners.
* **4**: The middle intersection of the service line.
* **6, 7**: The net posts (left and right).
* **8, 10**: The top service line corners.
* **9**: The middle intersection of the top service line.
* **11, 12**: The top outer corners of the court.

![select_keypoints_animation](https://github.com/user-attachments/assets/3c15131f-9943-477b-adeb-782cc32e8946)
![select_keypoints_animation](https://github.com/user-attachments/assets/3c15131f-9943-477b-adeb-782cc32e8946)
#### Inference results
![inference](https://github.com/user-attachments/assets/5a7432ff-35a6-4db4-acc2-cdb760b4bd8d)

# Collaborations
I am currently looking for collaborations to uplift this project to new heights. If you are interested feel free to e-mail me at jsilvawasd@hotmail.com.






