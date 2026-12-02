# Trigger_test.py
#
#  Trigger_test.py - program to output triggers on the parallel port to test
# 4D MEG system or SCAN/SynAMPS 
#
# outputs triggers sequentially using all 8 bits on the data
# lines of the PC parallel port
#
# Uses the PC parallel port so you need INPOUT32.DLL (and a P-Port)
# or INPOUTx64.DLL for newer 64 bit machines
#
# Author: Peter Teale April 2024
#
# 
reps = 4000 # number of triggers
codes = 8 #use bits 0 thru 7 to generate trigger codes 1,2,4,8,16,32,64 and 128
trig = 1 # this is bit 0 (1) on the P-Port
trigdur = .1 #this is the trigger duration for one trigger in seconds
InterTrig = 1 # time between triggers in seconds
#
#
import time
import threading
from ctypes import *
inpout = windll.LoadLibrary('INPOUTx64.DLL') #parallel port for triggers
lpt1 =  0xE030 # check P-port address to be sure, 0xE030 on new stim computer

# standard is 0x0378
#set up timing (use this instead of time.sleep for better timing on pre WIN8 machines)
def sleep(duration, get_now=time.perf_counter):
  now =  get_now()
  end = now + duration
  while now < end:
    now = get_now()
#
# Send one byte to the port address.
def setByte(port, value):
  return inpout.Out32(port, value)

def send_stim_train(port, freq, duration, marker_code=0, on_start=None, marker_duration=0.1):
        if freq <= 0:
            raise ValueError("Stimulation frequency must be greater than zero.")
        if duration <= 0:
            raise ValueError("Stimulation duration must be greater than zero.")

        Ptrigdur = 100e-6 #this is the trigger duration for one pulse in seconds
        NumPlse = int(duration*freq) #this is the number of pulses in a train
        PlsePeriod = 1/freq - Ptrigdur # this is the period of the pulse rate in seconds

        def code_stim():
            start_time = time.perf_counter()
            for i in range(NumPlse):
                setByte(port,marker_code | 1)
                if i == 0 and on_start is not None:
                    on_start()
                time.sleep(Ptrigdur)
                marker_active = time.perf_counter() - start_time < marker_duration
                setByte(port,marker_code if marker_active else 0)
                time.sleep(PlsePeriod)
            if time.perf_counter() - start_time < marker_duration:
                time.sleep(marker_duration - (time.perf_counter() - start_time))
                setByte(port,0)
        thread = threading.Thread(target=code_stim)
        thread.start()
        return thread


def trigout():
    for i in range(reps):
      for j in range(codes):
        trig = 2**(j)
        print ('Trig = ', trig)
        setByte(lpt1,trig) # set p-port bits for trigger code
        sleep(trigdur) # wait for trigger duration
        setByte(lpt1,0) # set all p-port bits low
        sleep(InterTrig) #wait for next trigger
        
#
#    
# trigout() #now run trigout
