import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from envs.othello import Othello
from agents.mc_action_value_agent import McActionValueAgent
from common.render import *
from tqdm import tqdm
from schemas.experiment import Experiment

def main():
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.7
    train_mode = False
    episodes = 100

    env = Othello(device="cpu")
    agent = McActionValueAgent(
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        train_mode=train_mode
    )
        
    path = rf"{os.path.dirname(__file__)}\policy.pkl"
    
    for episode in tqdm(
                    range(episodes),
                    desc=f"Game playing! episodes: {episodes}"):
        state = env.reset()
                
        while True:
            legal_actions = env.compute_legal_actions(state)
            action = agent.get_action(state, legal_actions)
            experiment : Experiment = env.step(action, legal_actions)
            agent.observe(experiment)
            agent.learn()

            if experiment.done:
                agent.end_episode()
                break
            
            state = experiment.next_state
    
    agent.save(path)
    
    print(len(agent.Q))
    # for data in agent.memory:
    #     state, action, reward, current_player, legal_actions = data
    #     render_q(
    #         state=state,
    #         Q=agent.Q,
    #         action_cnts=agent.action_cnts,
    #         state_cnts=agent.state_cnts,
    #         current_player=current_player,
    #         legal_actions=legal_actions,
    #         q_limit=1.0
    #     )
        

if __name__ == "__main__":
    main()