import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), r"../../../"))
from common.constants import *
from common.utils import *
from common.render import render_v
from tqdm import tqdm
from envs.othello import Othello
from agents.mc_state_value_agent import McStateValueAgent
from schemas.experiment import Experiment

def main():
    
    env = Othello(device="cpu")
    action = 0
    gamma = 0.9
    alpha = 0.1
    epsilon = None
    train_mode = False
    agent = McStateValueAgent(gamma, alpha, epsilon, train_mode)
    episodes = 1000
    
    for episode in tqdm(range(episodes),
                        desc="Gaming now!",
                        unit="episode"):
        state = env.reset()

        while True:
            legal_actions = env.compute_legal_actions(state)
            action        = agent.get_action(state, legal_actions)
            
            experiment : Experiment = env.step(action, legal_actions)
            agent.observe(experiment)
            agent.learn()

            if experiment.done:
                # for experiment in agent.memory:
                #     render_v(experiment.state, agent.V, agent.cnts, experiment.current_player)
                agent.end_episode()
                break
            
            state = experiment.next_state
    
    for v in agent.V.values():
        print(v)
        
if __name__ == "__main__":
    main()
