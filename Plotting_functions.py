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
from matplotlib.lines import Line2D
import seaborn as sns
import matplotlib.cm as cm
import matplotlib.colors as mcolors

def cumulative_water_plot(drop_happenings, mlperdrop = 0.011, ax=None) :  
    if ax == None : 
            ax = plt.gca()
    cumulative_coordinates = []
    cumul_water = 0
    for d in drop_happenings :
        cumul_water += mlperdrop 
        cumulative_coordinates.append([d[1], cumul_water])
    ax.plot([c[0]/60 for c in cumulative_coordinates], [c[1] for c in cumulative_coordinates])
    ax.set_title("Water consumption throughout the session")
    ax.set_xlabel("time(s)")
    ax.set_ylabel("Cumulative water (mL)")
    ax.set_ylim(-.1,6)

def runs_in5min_plot(running_t, ax=None) : 
    if ax == None : 
        plt.gca()
    # Only take the first time from each sublist
    first_start_times = sorted([sublist[0] for sublist in running_t if running_t])

    # Define bin size in seconds (5 minutes = 300 seconds)
    bin_size = 300

    # Determine the time range
    start_time = 0
    end_time = max(first_start_times) + bin_size  # Ensure the last run is included

    # Create bins from 0 to end_time, in 5-minute intervals
    bins = np.arange(start_time, end_time, bin_size)

    # Count how many first start times fall into each bin
    counts, _ = np.histogram(first_start_times, bins=bins)

    # Create readable bin labels (e.g., "0–5min", "5–10min")
    bin_labels = [f"{int(b/60)}–{int((b+bin_size)/60)}min" for b in bins[:-1]]

    # Plotting
    ax.bar(bin_labels, counts, width=0.6, color='skyblue', edgecolor='black')
    ax.set_xticklabels(bin_labels, rotation=45)
    ax.set_ylabel("Number of Runs")
    ax.set_title("Number of Runs per 5-Minute Block")

def reprent_function_plot(tl, a = 0, o1=0, o2=0, k=0, ax = None):
    if ax == None : 
            ax = plt.gca()
    x1s = np.linspace(0, tl)
    x2s = np.linspace(0, tl)
    y1s = []
    y2s = []
    for x in x1s :
        y1 = a + o1*(np.exp(-k*x))
        y2 = a + o2*(np.exp(-k*x))
        y1s.append(y1)
        y2s.append(y2)
    ax.plot(x1s, y1s, c='red')
    ax.plot(x2s, y2s, c='orange')
    ax.set_title('Depleting reward delivery freqences')
    ax.set_ylabel('Interval of frequencies')
    ax.set_xlabel(('Time in patch (s)'))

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



def wait_speed_correlation_plot(drop_happenings, idle_t, running_speed, ax= None) :
    if ax == None :
        ax = plt.gca()

    def group_consecutive_times(happenings):
        result = []
        current_group = [happenings[0][1]]  # Start with the first time

        for i in range(1, len(happenings)):
            if happenings[i][0] == happenings[i - 1][0]:  # Same side as before
                current_group.append(happenings[i][1])
            else:
                result.append(current_group)  # Save the previous group
                current_group = [happenings[i][1]]  # Start a new group

        result.append(current_group)  # Add the last group
        return result
    
    dropsperidle = group_consecutive_times(drop_happenings)

    def find_closest_run(points, z):
        valid_points = [p for p in points if p[0] > z]
        if not valid_points:
            return None
        closest_point = min(valid_points, key=lambda p: abs(p[0] - z))
        return closest_point
    
    time_before_leaving_speed = []
    for id, ds in zip(idle_t, dropsperidle):
        if len(ds) > 1 : 
            if id[-1] - ds[-1] >= 0 :
                time_before_leaving = id[-1] - ds[-1]
            else :
                time_before_leaving = id[-1] - ds[-2]

            next_speed = find_closest_run(running_speed, id[-1])
            if next_speed != None :
                if next_speed[1] >= 20 :  
                    time_before_leaving_speed.append([time_before_leaving, next_speed[1]])
                    # print('End of idle:', id[-1], 'Start of run:', next_speed[0])

    ax.plot([a[0] for a in time_before_leaving_speed], [a[1] for a in time_before_leaving_speed], 'k*', ms=3)
    ax.set_xlabel('Time waited before leaving')
    ax.set_ylabel('Speed of the next run')


def see_function(o1, k=0.03, a = .001, tl = 60, noise_level = 0.12, ax = None) :
    if ax == None : 
            ax = plt.gca()
            
    def expo_decrese(time, noisy = True) :
        f1 = a + o1*(np.exp(-k*time))
        if noisy == True : 
            noise = np.random.normal(0,  noise_level *(f1/o1))
        else : 
            noise = 0
        f1_noised = f1 + noise
        return (f1_noised)
    def represent_function(noisy = True) :
        
        x1s = np.linspace(0,tl)
        y1s = []
        for x in x1s :
            y1 = expo_decrese(x, noisy = noisy)
            y1s.append(y1)
        c = 'red' if noisy == False else 'gray'
        ax.plot(x1s, y1s, c=c)
    for i in np.arange(10):
        represent_function()
    represent_function(noisy=False)    


    ax.set_ylim(0,0.6)

    legend_elements = [
        Line2D([0], [0], color='red', marker='o', label='f(t) = ' + str(a) + '+' + str(o1) + '* e(-' + str(k) + '*t)'),
        Line2D([0], [0], color='gray', marker='o', label='f(t) + random noise')
    ]
    ax.legend(handles=legend_elements, loc='upper right')


def sliding_exploitation_bias(pos, mask, time_s, session_info, window_size=60, step_size=1, session_index=1, ax=None):
    if ax == None : 
        plt.gca()

    fast_side = 'L' if session_info[session_index]['L'] == 'fast' else 'R'
    window_size_frames = int(window_size / 0.04)
    step_size_frames = int(step_size / 0.04)
    
    bias_values = []
    bias_times = []

    for i in range(0, len(time_s) - window_size_frames, step_size_frames):
        window_pos = pos[i:i + window_size_frames]
        window_mask = mask[i:i + window_size_frames]
        fast_time, steady_time = 0, 0
        
        for x, m in zip(window_pos, window_mask):
            if m == 'False':
                if x < 30:
                    if fast_side == 'L': fast_time += 0.04
                    else: steady_time += 0.04
                elif x > 30:
                    if fast_side == 'R': fast_time += 0.04
                    else: steady_time += 0.04
        
        total = fast_time + steady_time
        if total > 0:
            if fast_side == 'L' : # Put the fast values in negative so that they are at the bottom (to be coherent with the trajectory plot)
                bias = (steady_time - fast_time) / total
            else :    
                bias = (fast_time - steady_time) / total
        else:
            bias = 0
        bias_values.append(bias)
        bias_times.append(time_s[i + window_size_frames // 2])
    
    if fast_side == 'L' : # Put the fast values in negative so that they are at the bottom (to be coherent with the trajectory plot)
        ax.axhspan(-1,0,0,max(time_s),color='darkred', alpha=.1)
        ax.axhspan(0,1,0,max(time_s),color='seagreen', alpha=.1)
    else : 
        ax.axhspan(0,1,0,max(time_s),color='darkred', alpha=.1)
        ax.axhspan(-1,0,0,max(time_s),color='seagreen', alpha=.1)
    ax.plot([t/60 for t in bias_times], bias_values,  color='k')
    ax.axhline(0, linestyle='--', color='black')
    ax.set_ylabel("Bias (Steady - Fast)")
    ax.set_xlabel("Time (min)")
    ax.set_title('Preference btw the Fast and Steady sides')
    
    return bias_times, bias_values

def plot_cumulative_rewards_EVSH(drop_happenings, session_info_dict, session_index=1, mlperdrop = 0.0065, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    
    # Determine which side is fast
    fast_side = 'L' if session_info_dict[session_index]['L'] == 'fast' else 'R'
    
    # Separate timestamps
    fast_times = sorted([t for side, t in drop_happenings if side == fast_side])
    steady_times = sorted([t for side, t in drop_happenings if side != fast_side])

    cumul_fast = list(range(1, len(fast_times)+1))
    cumul_steady = list(range(1, len(steady_times)+1))

    ax.plot([s/60 for s in steady_times],cumul_steady,  color='seagreen', label='Steady side')
    ax.plot([f/60 for f in fast_times],cumul_fast,  color='darkred', label='Fast side (negated)')

    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Cumulative rewards")
    ax.set_title("Cumulative reward comparison")
    volume_str = '%.2f' % (mlperdrop * len(drop_happenings))
    ax.text(0.1, cumul_fast[-1], f'total drops : {len(drop_happenings)} = {volume_str} mL',fontsize=10, verticalalignment='top')

    # ax.legend()
    return ax


def plot_dropperstay_EVSH(exp_list, session_infos, color_code, session_index = 1, ax=None) :
    if ax == None : 
        ax = plt.gca()

    for e in exp_list : 
        ax.plot(e[1][0]/60, len(e[1]), c=color_code[session_infos[session_index][e[0]]], marker = '*', ms = 3)
 
    ax.set_xlabel("Start of the exploitation (s)")
    ax.set_title('Drops obtained per patch encounter')
    ax.set_ylabel('# of drops')
    ax.set_ylim(0,12)
    ax.set_yticks(np.arange(0, 11, 1))
    ax.set_yticklabels([str(y) if y % 2 == 0 else '' for y in np.arange(0, 11, 1)])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_exploitation_time_EVSH(exp_list, session_infos, color_code, session_index = 1, ax= None) :
    if ax ==  None : 
        ax = plt.gca()
    for e in exp_list : 
        i = e[1]
        side = e[0]
        ax.plot(i[0]/60 , i[-1] - i[0], 'o', c=color_code[session_infos[session_index][side]], ms = 5)
    ax.set_title('Exploitation time')
    ax.set_ylabel('Idle duration (s)', c='orange')
    ax.set_xlabel('explotation start time (min)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_waitbeforeleaving_EVSH(exploitations, idle_t, session_infos, color_code, session_index = 1, ax= None) : 
    wait_infos = [[[], [], [], []] for _ in idle_t] #for each idle : 'side', idle t, rewards t, time waited
    if ax ==  None : 
        ax = plt.gca()
    fast_side = 'L' if session_infos[session_index]['L'] == 'fast' else 'R'
    for i, idle in enumerate(idle_t):
        corresp_exploitation = min(exploitations, key=lambda exploit: abs(exploit[1][0] - idle[0]))
        wait_infos[i][0] = corresp_exploitation[0]
        wait_infos[i][1] = idle
        wait_infos[i][2] = corresp_exploitation[1]
        waited = idle[-1] - corresp_exploitation[1][-1]
        if waited < 0 :
            if len(corresp_exploitation[1]) >= 2 : 
                waited = idle[-1] - corresp_exploitation[1][-2]
            else : 
                waited = 0
        wait_infos[i][3] = waited

    for w in wait_infos : 
        c = color_code[session_infos[session_index][w[0]]]
        ax.plot(w[1][0]/60, w[3], '*', c = c, ms= 3)
    ax.set_xlabel("Start of the exploitation (s)")
    ax.set_ylabel("time (s)")
    ax.set_title("Time waited after the last drop to leave")
    ax.set_ylim(-.1, 30)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_speed_EVSH(running_Xs, running_speed, time, session_info_dictionnary, color_code, session_index = 1, ax= None) :
    for rx, rs in zip(running_Xs, running_speed) : 
        if rx[-1] - rx[0] > 0 : # From low to high, running towards right, color needs to correspond to the right side
            ax.plot(rs[0] , rs[1], ':o', c= color_code[session_info_dictionnary[session_index]['R']], ms=5)
        if rx[-1] - rx[0] < 0 : # From high to low, running towards left, color needs to correspond to the left side
            ax.plot(rs[0] , rs[1], ':o', c= color_code[session_info_dictionnary[session_index]['L']], ms=5)
    legend_elements = [
        Line2D([0], [0], marker='o', ls='None', c='w', label='towards fast', markerfacecolor='darkred', markersize=5),
        Line2D([0], [0], marker='o', ls='None', c='w', label='towards steady', markerfacecolor='seagreen', markersize=5)]

    ax.legend(handles=legend_elements, loc='upper right')
    ax.set_xticks(np.arange(0, max(time), 300), labels = (np.arange(0, max(time), 300) / 60).astype(int))
    ax.set_ylim(0,80)
    ax.set_title('Speed of the runs througout the session')
    ax.set_xlabel('Run start time (s)')
    ax.set_ylabel('Run speed (cm/s)', c='dodgerblue')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_indiv_cumul_EVSH(exploitations, session_info_dict, color_code, session_index=1, ax=None):
    if ax is None:
        ax = plt.gca()
    fig = ax.get_figure()

    # Normalize the first drop time relative to session duration
    session_end = max([max(t[1]) for t in exploitations if t[1]])
    fast_side = 'L' if session_info_dict[session_index]['L'] == 'fast' else 'R'

    for side, times in exploitations:
        if not times:
            continue

        # Align to first drop
        t0 = times[0]
        aligned_times = [t - t0 for t in times if (t - t0) <= 60]
        if not aligned_times:
            continue

        y_vals = np.arange(1, len(aligned_times) + 1)

        # Normalize time for colormap
        norm_val = t0 / session_end
        cmap = cm.Reds if side == fast_side else cm.Greens
        color = cmap(norm_val)

        ax.step(aligned_times, y_vals, where='post', color=color, alpha=0.9)
        ax.plot(aligned_times[-1], y_vals[-1], 'o', color=color)

    # Axis labels and styling
    ax.set_ylim(0,12)
    ax.set_xlabel("Time since first drop (s)")
    ax.set_ylabel("Cumulative rewards")
    ax.set_title("Cumulative rewards for each exploitation")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_indiv_cumul_EVSH_legend(exploitations, ax=None):
    if ax is None:
        ax = plt.gca()

    session_end = max([max(t[1]) for t in exploitations if t[1]])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)  # Remove all spines

    norm = mcolors.Normalize(vmin=0, vmax=session_end)
    bar_width = 0.2
    spacing = 0.1

    # Green (Steady) bar
    cbar_green_ax = ax.inset_axes([0.0, 0.1, bar_width, 0.8])
    cb_green = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cm.Greens),
                            cax=cbar_green_ax, orientation='vertical')
    cb_green.set_ticks([])

    # Red (Fast) bar
    red_bar_left = bar_width + spacing
    cbar_red_ax = ax.inset_axes([red_bar_left, 0.1, bar_width, 0.8])
    cb_red = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cm.Reds),
                          cax=cbar_red_ax, orientation='vertical')
    cb_red.set_ticks([])

    # Side labels
    ax.text(0.1, 1.0, 'Steady', fontsize=10, ha='center', va='bottom')
    ax.text(red_bar_left + bar_width / 2, 1.0, 'Fast', fontsize=10, ha='center', va='bottom')

    # Vertical arrow to the right of the red bar
    arrow_x = red_bar_left + bar_width + 0.1
    arrow_y_start = 0.1
    arrow_y_end = 0.9

    ax.annotate('', 
                xy=(arrow_x, arrow_y_end), xytext=(arrow_x, arrow_y_start),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                xycoords='axes fraction')

    # Label above the arrow
    ax.text(arrow_x + .1, .2, 'Session Progression', ha='center', va='bottom', fontsize=10, transform=ax.transAxes, rotation = 90)


def time_freqeuncy_plot(exploitations, idle_t, session_infos, session_index = 1, ax= None) :
    if ax ==  None : 
        ax = plt.gca()
    fast_side = 'L' if session_infos[session_index]['L'] == 'fast' else 'R'
    t_f = []
    last_idle_t = idle_t[-1][-1]
    for i, idle in enumerate(idle_t):
        corresp_exploitation = min(exploitations, key=lambda exploit: abs(exploit[1][0] - idle[0]))
        if len(corresp_exploitation[1]) > 1 : 
            side = corresp_exploitation[0]
            start_of_explotation = idle[0]
            time_stayed = idle[-1] - idle[0]
            freq_when_leaving = (len(corresp_exploitation[1])-1)/time_stayed
            t_f.append([side, start_of_explotation, time_stayed, freq_when_leaving])

    for n in t_f : 
        side = n[0]
        norm_val = n[1] / last_idle_t #relative time of the idle compared to the last recorded idle time
        cmap = cm.Reds if side == fast_side else cm.Greens
        c = cmap(norm_val+.1)
        ax.plot(n[2], n[3], '*', c = c, ms= 5)
    ax.set_xlabel("Time stayed in patch (s)")
    ax.set_ylabel("Frequency when leaving")
    ax.set_title("Relation between the time spend in patch and the frequency of delivery when left")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return t_f

def idletime_distribution(idle_t, idle_Xs, session_info_dictionnary, color_code, session_index = 1, ax1=None, ax2=None) :
    if ax1 ==  None : 
        ax1 = plt.gca()
        ax2 = plt.gca()

    L_idle_lenghts = []
    R_idle_lenghts= []
    for t, Xs in zip(idle_t, idle_Xs) : 
        if Xs[0] < 20 : 
            L_idle_lenghts.append((t[-1]-t[0])/60)
            ax1.plot(t[0]/60 , t[-1] - t[0], 'o', c=color_code[session_info_dictionnary[session_index]['L']], ms = 5)
        else :
            R_idle_lenghts.append((t[-1]-t[0])/60)
            ax1.plot(t[0]/60, t[-1] - t[0], 'o', c=color_code[session_info_dictionnary[session_index]['R']], ms = 5)
            
    all_idle_lengths = L_idle_lenghts + R_idle_lenghts
    bin_edges = np.histogram_bin_edges(all_idle_lengths, bins=100)
    ax2.hist(L_idle_lenghts,bins=bin_edges, alpha=0.5, color=color_code[session_info_dictionnary[session_index]['L']], label='Left idles')
    ax2.hist(R_idle_lenghts,bins=bin_edges, alpha=0.5, color=color_code[session_info_dictionnary[session_index]['R']], label='Right idles')


    ax1.set_title('Exploitation time')
    ax1.set_ylabel('Idle duration (s)', c='orange')
    ax1.set_xlabel('explotation start time (min)')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_ylim(0,60)

    ax2.set_title('Idle duration distribution depending on the side exploited')
    ax2.set_xlabel('exploitation time (min)')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend()