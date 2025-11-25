import numpy as np
import pandas as pd
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import copy
from scipy.ndimage import gaussian_filter as smooth
import glob
from scipy import stats
import os
from os import listdir
import heapq
from itertools import groupby
import seaborn as sns
import pickle

def interpolate_fragments(data):
    result = []  # The result list where interpolated values will be added
    n = len(data)
    i = 0
    middle = max(data)/2
    midlecoordinates = [d for d in data if (middle-30) < d < (middle+30) ]
    target_value = max(set(midlecoordinates), key=midlecoordinates.count)
    print(target_value)
    while i < n:
        if data[i] == target_value:
            # Find the start and end of the target fragment
            start = i - 1 if i > 0 else 0
            fragment_start_value = data[start] if start >= 0 else data[i]

            end = i
            while end < n and data[end] == target_value:
                end += 1

            fragment_end_value = data[end] if end < n else fragment_start_value
            fragment_length = end - i

            # Linear interpolation between fragment_start_value and fragment_end_value
            interpolated_values = np.linspace(fragment_start_value, fragment_end_value, fragment_length + 2)[1:-1]

            result.extend(interpolated_values.tolist())

            # Update index to skip the processed fragment
            i = end
        else:
            result.append(data[i])
            i += 1

    return result

# This calculates the speed at each position
def compute_speed(dataPos, dataTime) :
    rawdata_speed = {}
    deltaXPos = (np.diff(dataPos))
    deltaTime = (np.diff(dataTime))
    rawdata_speed = np.divide(deltaXPos, deltaTime)
    rawdata_speed = np.append(rawdata_speed, 0)
    return rawdata_speed.astype('float32')

# This uses a KDE to check where the animal was slow and close to the plateforms (interrun)
# It returns 6 lists : Running X : all X position but the ones where KDE was > threshold (mask is true) are transform to None
#                      Idle Xs : same dynamic but with < threshold
#                      Running_t : the time stamps corresponding to the positions
#                      Idle Xs : same dynamic
def extract_R_IR(Xs, T_F_mask, time, tm_speed) :

    running_Xs = [list(x for x, mask in group) for key, group in groupby(zip(Xs, T_F_mask), key=lambda x: x[1]) if key == 'True']
    idle_Xs = [list(x for x, mask in group) for key, group in groupby(zip(Xs, T_F_mask), key=lambda x: x[1]) if key == 'False']
    none_Xs = [list(x for x, mask in group) for key, group in groupby(zip(Xs, T_F_mask), key=lambda x: x[1]) if key == 'not_engaged']
    
    running_t = [list(t for t, mask in group) for key, group in groupby(zip(time, T_F_mask), key=lambda x: x[1]) if key == 'True']
    idle_t = [list(t for t, mask in group) for key, group in groupby(zip(time, T_F_mask), key=lambda x: x[1]) if key == 'False']
    none_t = [list(t for t, mask in group) for key, group in groupby(zip(time, T_F_mask), key=lambda x: x[1]) if key == 'not_engaged']
    idle_duration = []
    for i, idle in enumerate(idle_t) :
        duration = abs(idle[-1] - idle[0]) if idle else 0
        idle_duration.append([idle[0], duration])
    
    running_speed = []
    for i, run in enumerate(running_Xs) : 
        distance_run = abs(run[0] - run[-1])
        total_time_run = abs(running_t[i][0] - running_t[i][-1])

        if total_time_run > 0:
            # Calculate speed of the run (accounting for treadmill speed)
            running_speed.append([running_t[i][0], distance_run / total_time_run - tm_speed])
    return running_Xs, idle_Xs, none_Xs, running_t, idle_t, none_t, idle_duration, running_speed

# The value imput should be a list with the time stamp and the value. The function separates the values based on which bloc the timestamp belongs to.
def bin_values(value, bloc_dels) :
    binned_value = []
    for b in bloc_dels :
        binned_value.append([v for v in value if b[0] <= v[0] <= b[1]])
    return binned_value
    
    
def runs_in5min_plot(running_speed, duration, ax= None) :
    if ax == None : 
            ax = plt.gca()
    time_del = [(300*i, 300*(i+1)) for i in range(duration // 300)]
    med_run_per_min = []
    for deli in time_del :
        runs = [r[1] for r in running_speed if deli[0] < r[0] < deli[1]] 
        
        med_run_per_min.append(len(runs))
    # ax.plot([(d[1] + d[0]) / 2 for d in time_del], med_run_per_min, "*" , ms = 5)
    ax.bar([(d[1] + d[0]) / 2 for d in time_del], med_run_per_min, width=290, edgecolor="darkblue", color="azure")
    ax.set_xticks(np.arange(0, duration+1, 300))
    ax.set_title("Numbre of rus within blocs of 5 min")  
    ax.set_ylabel("Number of runs")  
    ax.set_xlabel("time(s)")  
    ax.set_ylim(0,30)

def removeSplits_Mask(inputMask, inputPos):
    correctedMask = [list(group) for key, group in groupby(inputMask, lambda x: x == True)]
    splitPos = []
    middle = max(inputPos)/2
    count = [0, 0, 0, 0, 0, 0]
    start, end = 0, 0
    for elem in correctedMask:
        start = end
        end = start + len(elem)
        splitPos.append(inputPos[start:end])
    for m, p in zip(correctedMask, splitPos):
        if p[0] < middle and p[-1] < middle:
            if m[0] == False:
                pass 
                # all positions in left but it's a stay so it ok
            if m[0] == True:
                # all positions in left but it's a run
                correctedMask[count[5]] = ['False' for val in m] # transform that chunk into an idle
                count[0] += 1
            count[5] += 1 # keep track of what chunck I'm at
            
        elif p[0] > middle and p[-1] > middle:
            if m[0] == False:
                pass
                # all positions in right but it's a stay so it ok
            if m[0] == True:
                # all positions in right but it's a run
                correctedMask[count[5]] = ['False' for val in m] # transform that chunk into an idle
                count[1] += 1
            count[5] += 1
            
        elif p[0] < middle and p[-1] > middle:
            if m[0] == True:
                pass
                # print("runLR")
            if m[0] == False:
                # was considered a stay but went from left to right
                correctedMask[count[5]] = ['True' for val in m]
                count[2] += 1
            count[5] += 1
            # print(m, p, "left right")
        elif p[0] > middle and p[-1] < middle:
            if m[0] == True:
                pass
                # print("runRL")
            if m[0] == False:
                # was considered a stay but went from lright to left
                correctedMask[count[5]] = ['True' for val in m]
                count[3] += 1
            count[5] += 1
            # print(m, p, "right left")
        else:  # print(m, p, "bbb")
            count[4] += 1
            count[5] += 1
    # print(count)
    return np.concatenate(correctedMask)


def group_exploitations(events): #import the drop happenings in the form of [['side','time']]
    result = []
    times = [events[0][1]]
    prev_side = events[0][0]  # First side

    for i in range(1, len(events)):
        side, time = events[i]

        if side == prev_side:
            times.append(time)
        else:
            result.append([prev_side, times])  # Store previous group
            times = [time]  # Reset timelist
            prev_side = side  # Update current side

    # Append last group
    result.append((prev_side, times))
    return result


def detect_run_epochs(cut_off_speed, speeds, trajectory_times, pause_min_duration, run_min_duration):
    """
    Corrected by David
    Identifies continuous epochs during which the mouse is moving above a certain speed (cut_off_speed).
    A minimal duration of low speed is necessary to be considered as the end of a run.
    Similarly, a minimal duration of high speed is necessary to be considered as a run.
    """
    run_epochs = []
    is_in_epoch = False  # Flag to track if we are currently in a running epoch
    epoch_start_index = 0

    if len(speeds) != len(trajectory_times):
        raise ValueError("speeds and trajectory_times have different lengths")

    for i in range(len(speeds)):
        if speeds[i] >= cut_off_speed:  # Speed above cut-off value
            if not is_in_epoch: # if the previous trajectory speed was not part of running epoch then this will be a start of a new epoch
                epoch_start_index = i  # Mark the beginning of a new epoch
                is_in_epoch = True
        else: # the speed of the current data point is below the treshold
            if is_in_epoch: # if we were in a run epoch just before (1st point below the treshold)
                # Check first if the pause between this epoch's starting point (trajectory_times[epoch_start_index]) and  
                # the previous epoch' last point trajectory_times[run_epochs[-1][1]] is shorter than the minimal time for a pause
                # then the previous epoch  should be extended to the previous data point.  
                if run_epochs and (trajectory_times[epoch_start_index] - trajectory_times[run_epochs[-1][1]] < pause_min_duration):
                    run_epochs[-1][1] = i - 1  # Extend the previous epoch
                else: # the pause has been long enough then we terminate the run epoch  other previous 
                    run_epochs.append([epoch_start_index, i - 1])  # Add new epoch
                is_in_epoch = False
            
    # Final check for any epoch still in progress
    if is_in_epoch:
        if run_epochs and (trajectory_times[epoch_start_index] - trajectory_times[run_epochs[-1][1]] < pause_min_duration):
            run_epochs[-1][1] = len(speeds) - 1
        elif (trajectory_times[-1] - trajectory_times[epoch_start_index]) >= run_min_duration:
            run_epochs.append([epoch_start_index, len(speeds) - 1])

    # Remove epochs that are too short
    run_epochs = [epoch for epoch in run_epochs if (trajectory_times[epoch[1]] - trajectory_times[epoch[0]]) >= run_min_duration]
    
    # Adjust the start and end of each epoch based on acceleration. The idea is that with the threshold method we miss the beginning and enf of the run
    # for the starting point. We are going back and find the point at wich the animal acceleration is less than 40% 
    # than the acceleration at the moment at which he passed the treshold. 
    clean_run_epochs = [None] * len(run_epochs)
    for index,epoch in enumerate(run_epochs):
        clean_run_epochs[index] = epoch.copy()
        epoch_start, epoch_end = epoch[0], epoch[1]
        # Adjust the start of the epoch
        current_point = epoch_start
        acceleration_at_crossing=(speeds[current_point + 1] - speeds[current_point]) / (trajectory_times[current_point + 1] - trajectory_times[current_point])
        while current_point > 0:
            previous_acceleration = (speeds[current_point] - speeds[current_point - 1]) / (trajectory_times[current_point] - trajectory_times[current_point - 1])
            if previous_acceleration <= (0.1 * acceleration_at_crossing) or previous_acceleration <= 0:
                break
            current_point -= 1
            #print(f'it went backward on epoch {index}')
        clean_run_epochs[index][0] = current_point

    #Adjust the end of the epoch
    #We are going forward after the speed crossed downward the speed threshold and find the point at wich the animal acceleration is less than 40% 
    #than the acceleration at the moment at which it passed the treshold. 
        current_point = epoch_end
        acceleration_at_crossing=(speeds[current_point - 1] - speeds[current_point]) / (trajectory_times[current_point] - trajectory_times[current_point-1])
        while current_point < len(speeds) - 1:
            next_acceleration = (speeds[current_point] - speeds[current_point + 1]) / (trajectory_times[current_point+1] - trajectory_times[current_point])
            if next_acceleration <= (0.1 * acceleration_at_crossing) or next_acceleration <= 0:
                break
            current_point += 1
            #print(f'it went forward on epoch {index}')
        clean_run_epochs[index][1] = current_point

    
   
    return clean_run_epochs,run_epochs # We return also run_epochs for the sake of plotting. 

# Define the function that defines the not enfaged parts
def not_engaged_separation(inputMask, time, inputPos) :
    corrected_Mask = [list(group) for key, group in groupby(inputMask, lambda x: x == 'True')]
    left_bound = 20
    right_bound = max(inputPos) - 20
    start, end = 0, 0
    splitPos = []
    splitTime = []
    for elem in corrected_Mask:
        start = end
        end = start + len(elem)
        splitPos.append(inputPos[start:end])
        splitTime.append(time[start:end])
    for i, (m, p, t) in enumerate(zip(corrected_Mask, splitPos, splitTime)):
        start = end
        end = start + len(m)
        if m[0] ==  'False' : 
            if sum(left_bound < i < right_bound for i in p) >= (.2*len(p)) : 
                corrected_Mask[i] = ['not_engaged' for val in m]
            else :
                pass
        elif m[0] ==  'True' :  
            deltapos = abs(p[-1] - p[0])
            deltatime = abs(t[-1] - t[0])
            speed = deltapos/deltatime
            if speed < 5 : 
                corrected_Mask[i] = ['not_engaged' for val in m]
            else :
                pass
    return np.concatenate(corrected_Mask)


def save_as_pickle(base_dir, data, animal, session, name):
    filePath = base_dir+os.sep+animal+os.sep+session
    if not os.path.exists(filePath):
        os.mkdir(filePath)
    savePath = os.path.join(filePath, name)
    pickle.dump(data, open(savePath, "wb"))

def get_from_pickle(base_dir, animal, session, name) : 
    filePath = base_dir+os.sep+animal+os.sep+session+os.sep+name
    if not os.path.exists(filePath):
        data = None
    else : 
        print('openning', filePath)
        data = pickle.load(open(filePath, "rb"))
    return data
    
    