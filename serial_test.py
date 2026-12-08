import serial
import time

ser = serial.Serial('COM3', 9600)  # change COM port
time.sleep(2)

while True:
    ser.write(b"0,0,0,0,0\n")
    time.sleep(2)
    ser.write(b"90,90,90,90,90\n")
    time.sleep(2)