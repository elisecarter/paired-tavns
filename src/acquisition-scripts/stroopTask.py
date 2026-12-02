from psychopy import visual, core, event
import random, datetime, time
import argparse, json
import csv, os
import sys
import threading
from experiment_utils import Experiment


def run_stroop_task(exp, config):
    """
    Stroop Color-Word Task
    """
    # Create data directories & paths
    date_str = exp.datetime.strftime("%Y%m%d")
    datetime_str = exp.datetime.strftime("%Y%m%d-%H%M")
    stroopDir = os.path.join("Data", exp.ID, date_str, datetime_str)
    if not os.path.exists(stroopDir):
        os.makedirs(stroopDir)
    stroopPath = os.path.join(stroopDir, f"{datetime_str}_stroopTrials.csv")
    
    # Window setup
    win = visual.Window(fullscr=True, color='grey', units='norm',screen=0)
    fixation = visual.TextStim(win, text='+', color='black', height=0.2, pos=(0, 0))
    stimulus = visual.TextStim(win, text='', color='black', height=0.25, pos=(0, 0))
    buttons = {
        'red': visual.TextBox2(win, text='RED', color='black', letterHeight=0.08, pos=(-0.6, -0.5), size=(0.35, 0.3),borderColor='black',alignment='center'),
        'green': visual.TextBox2(win, text='GREEN', color='black', letterHeight=0.08, pos=(-0.20, -0.5), size=(0.35, 0.3),borderColor='black',alignment='center'),
        'blue': visual.TextBox2(win, text='BLUE', color='black', letterHeight=0.08, pos=(0.20, -0.5), size=(0.35, 0.3),borderColor='black',alignment='center'),
        'yellow': visual.TextBox2(win, text='YELLOW', color='black', letterHeight=0.08, pos=(0.6, -0.5), size=(0.35, 0.3),borderColor='black', alignment='center'),
    }
    # Calculate number of trials per condition
    num_incongruent_trials = int(15)
    num_congruent_trials = num_incongruent_trials
 
    # Generate trials with equal number of congruent and incongruent stimuli
    words = ['RED', 'GREEN', 'BLUE', "YELLOW"]
    colors = ['red', 'green', 'blue','yellow']
    key_mapping = {'red': ['r', '1','a'], 
                   'green': ['g','2','s'], 
                   'blue': ['b', '3', 'd'], 
                   'yellow': ['y', '4', 'f']}
    # Build a reverse mapping to quickly lookup the color from a key press
    reverse_mapping = {k: color for color, keys in key_mapping.items() for k in keys}
    all_keys = [key for keys in key_mapping.values() for key in keys]
    trials = []
    for _ in range(num_congruent_trials): # Generate congruent trials
        word = random.choice(words)
        color = word.lower()
        trials.append({'word': word, 'color': color, 'congruent': True})
    for _ in range(num_incongruent_trials): # Generate incongruent trials
        word = random.choice(words)
        color = random.choice([c for c in colors if c != word.lower()])
        trials.append({'word': word, 'color': color, 'congruent': False})
    random.shuffle(trials)

    # Show instructions
    instructions = visual.TextStim(
        win, text=(
            "In this task, you will see words displayed in different colors.\n\n"
            "Your job is to press the key corresponding to the COLOR of the word, ignoring what the word says.\n\n"
            "Press any key to start."
        ),
        color="white", height=0.1, pos=(0, 0)
    )
    instructions.draw()
    win.flip()
    event.waitKeys() 
    core.wait(1)

    # Open a CSV file to save data
    with open(stroopPath, 'w', newline='') as csvfile:
        fieldnames = [
            'participant_id', 'condition', 'block_number', 'condition_order',
            'trial_number', 'trial_type', 'stim_word', 'stim_color', 'response_side',
            'rt', 'correct', 'score', 'fixation_jitter_s', 'fixation_onset_task_s',
            'cue_onset_task_s', 'response_task_s', 'stimulation_scheduled_task_s',
            'stimulation_actual_port_write_task_s'
        ]
        stroopWriter = csv.DictWriter(csvfile, fieldnames=fieldnames)
        stroopWriter.writeheader()

        score = 0
        taskClock = core.MonotonicClock()
        condition = config.get('condition', 'practice')
        block_number = config.get('block_no', '')
        condition_order = json.dumps(config.get('condition_order', []))
        reinforcement_conditions = {'reinforcement_tavns', 'sham'}
        for idx, trial in enumerate(trials):
            event_label = 'cue_congruent' if trial['congruent'] else 'cue_incongruent'
            fixation_jitter_s = random.uniform(1.0, 2.0)
            stimulation_scheduled_time = ''
            stimulation_actual_time = ''
            fixation_onset_time = ''
            cue_onset_time = ''
            response_time = ''

            # Start fixation
            fixation.autoDraw = True
            if exp.trigger_stim and condition == 'priming_tavns':
                priming_stim_started = threading.Event()

                def record_priming_stim_start():
                    nonlocal stimulation_actual_time
                    stimulation_actual_time = taskClock.getTime()
                    priming_stim_started.set()

                def start_priming_stimulation():
                    nonlocal fixation_onset_time, stimulation_scheduled_time
                    fixation_onset_time = taskClock.getTime()
                    stimulation_scheduled_time = fixation_onset_time
                    marker_label = 'fixation_start' if exp.send_trigger_codes else None
                    exp.send_trigger(
                        'stim_on',
                        marker_label=marker_label,
                        on_stim_start=record_priming_stim_start
                    )

                win.callOnFlip(start_priming_stimulation)
            win.flip()
            if not (exp.trigger_stim and condition == 'priming_tavns'):
                fixation_onset_time = taskClock.getTime()
            if exp.trigger_stim and condition == 'priming_tavns':
                if not priming_stim_started.wait(timeout=1):
                    raise RuntimeError("Priming stimulation did not start at fixation onset.")
                exp.log_event(f"stim_{condition}")
            elif exp.send_trigger_codes:
                exp.send_trigger('fixation_start')
            exp.log_event("fixation_start")
            core.wait(fixation_jitter_s)
            
            # Show stimulus
            stimulus.setText(trial['word'])
            stimulus.setColor(trial['color'])
            stimulus.draw()
            for button in buttons.values():
                button.draw()
            fixation.autoDraw = False
            win.flip()
            trialClock = core.MonotonicClock()  # track exact stimulus (cue) time
            cue_onset_time = taskClock.getTime()

            # Push trigger code to DAQ
            if exp.send_trigger_codes: exp.send_trigger(event_label)
            exp.log_event(event_label)

            # Wait for response
            keys = event.waitKeys(keyList=all_keys,timeStamped=trialClock) # type: ignore
            rt = keys[0][1]  # Get the response time from the key press # type: ignore
            response_time = cue_onset_time + rt

            # Get the color associated with the key pressed
            response = reverse_mapping.get(keys[0][0]) if keys else None
            correct = response == trial['color']
            
            if correct:
                if exp.send_trigger_codes: exp.send_trigger('response_correct') 
                exp.log_event('response_correct') # LSL event
                if exp.trigger_stim and condition in reinforcement_conditions:
                    stimulation_scheduled_time = response_time + 0.2
                    delay = stimulation_scheduled_time - taskClock.getTime()
                    if delay > 0:
                        core.wait(delay)
                    stimulation_started = threading.Event()

                    def record_reinforcement_stim_start():
                        nonlocal stimulation_actual_time
                        stimulation_actual_time = taskClock.getTime()
                        stimulation_started.set()

                    exp.send_trigger('stim_on', on_stim_start=record_reinforcement_stim_start)
                    if not stimulation_started.wait(timeout=1):
                        raise RuntimeError("Reinforcement stimulation did not start.")
                    exp.log_event(f"stim_{condition}")
                exp.correct_sound.stop()  # Stop the sound if it was playing
                exp.correct_sound.play()
                score += 1
                #buttons[response].borderColor = 'green'  # Change button color to green for correct response
            else:
                if exp.send_trigger_codes: exp.send_trigger('response_incorrect') # send trigger code for response
                exp.log_event('response_incorrect') # LSL event
                exp.incorrect_sound.stop()  # Stop the sound if it was playing
                exp.incorrect_sound.play()
                score -= 1
                #buttons[response].borderColor = 'red'  # Change button color to red for incorrect response
                    
            fixation.draw()
            win.flip()
            response_side = 'left' if response in ['red', 'green'] else 'right' if response in ['blue', 'yellow'] else 'unknown'
            # Save data
            stroopWriter.writerow({
                'participant_id': exp.ID,
                'condition': condition,
                'block_number': block_number,
                'condition_order': condition_order,
                'trial_number': idx + 1,
                'trial_type': trial['congruent'],
                'stim_word': trial['word'],
                'stim_color': trial['color'],
                'response_side': response_side,
                'rt': rt,
                'correct': correct,
                'score': score,
                'fixation_jitter_s': fixation_jitter_s,
                'fixation_onset_task_s': fixation_onset_time,
                'cue_onset_task_s': cue_onset_time,
                'response_task_s': response_time,
                'stimulation_scheduled_task_s': stimulation_scheduled_time,
                'stimulation_actual_port_write_task_s': stimulation_actual_time
            })

            
            # Wait until post-stimulus duration 
            remaining_time =  (rt + config['poststim_dur']) - trialClock.getTime()
            if remaining_time > 0:
                core.wait(remaining_time)
            
            
        visual.TextStim(win, text=f"End of task.\n\n Score: {score}", color="white", height=0.1, pos=(0, 0)).draw()
        win.flip()
        core.wait(3)  # Wait for 3 seconds before closing the window
        win.close()

def get_default_config():
    """Return default configuration values for the SCWT task."""
    return {
        "experiment": "SCWT",
        "datetime": datetime.datetime.today(),
        "num_trials": 30,   # Number of trials in the experiment
        "ratio_incongruent": 0.5,   # Ratio of incongruent trials to total trials
        "poststim_dur": 3.0,     # Duration of fixation after response
        "stim_dur": 0.5,    # stimulation train duration
    }


def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stroop Task")
    parser.add_argument("--config", required=False, help="Path to configuration file (optional)")
    args = parser.parse_args()

    # Load config if provided, otherwise use empty dict for defaults
    loaded_config = load_config(args.config) if args.config else {}
    
    # Start with defaults and update with any provided config values
    config = get_default_config()
    config.update(loaded_config)
    config["stim_dur"] = 0.5
    if config['condition'] == "practice":
        config.update({
        "trigger_stim": False,
        "num_trials": 10,
    })
    
    
    # Initialize the experiment with configuration
    exp = Experiment(config)
    exp.setup_data_streams()
    exp.setup_stimulation_trigger()

    # Run the task...
    print("Starting stroop task...")
    try:
        run_stroop_task(exp, config)
    except KeyboardInterrupt:
        print("\nTask interrupted by user (Ctrl+C).")
        exp.stop_threads()
        exp.cleanup()
    except Exception as e:
        print("An error occurred during the task:", e)
        exp.stop_threads()
        exp.cleanup()
        raise
    exp.save_data()
    exp.stop_threads()
    exp.cleanup()
    print("Stroop task completed.")
