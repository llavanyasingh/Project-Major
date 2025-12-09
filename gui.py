# gui.py
import PySimpleGUI as sg
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time

def image_to_data(im):
    # im is BGR numpy
    img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    return ImageTk.PhotoImage(image=img)

class SimpleGUI:
    def __init__(self, window_title='Assistive Vision', video_size=(640,480)):
        sg.theme('DarkBlue')
        layout = [
            [sg.Text('Assistive Vision System', size=(40,1), font=('Any',20))],
            [sg.Image(filename='', key='-IMAGE-')],
            [sg.Button('Start', key='-START-'), sg.Button('Stop', key='-STOP-'), sg.Button('Calibrate Depth', key='-CAL-'),
             sg.Button('Toggle Model', key='-TOGGLE-'), sg.Button('Run Eval', key='-EVAL-')],
            [sg.Text('Model:'), sg.Text('', key='-MODEL-'), sg.Text('FPS:'), sg.Text('', key='-FPS-'),
             sg.Text('Last Voice:'), sg.Text('', key='-VOICE-')],
            [sg.Button('Ask (Voice)', key='-ASK-'), sg.Input(key='-TEXT-'), sg.Button('Ask (Text)', key='-ASKT-')],
            [sg.StatusBar('', size=(80,1), key='-STATUS-')]
        ]
        self.window = sg.Window(window_title, layout, location=(100,100), finalize=True)
        self.window['-IMAGE-'].update(data=None, size=video_size)
    def update_frame(self, frame):
        imgbytes = image_to_data(frame)
        self.window['-IMAGE-'].update(data=imgbytes)
    def set_status(self, text):
        self.window['-STATUS-'].update(text)
    def set_model(self, model_name):
        self.window['-MODEL-'].update(model_name)
    def set_fps(self, fps):
        self.window['-FPS-'].update(f"{fps:.1f}")
    def set_voice(self, text):
        self.window['-VOICE-'].update(text)
    def read(self, timeout=0):
        return self.window.read(timeout=timeout)
    def close(self):
        self.window.close()
