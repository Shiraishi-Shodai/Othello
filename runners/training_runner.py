import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from envs.othello import Othello
from common.utils import get_device
from schemas.metrics import Metrics
from agents.interfaces.trainable_agent import TrainableAgent
from tqdm import tqdm
from schemas.experiment import Experiment

class TrainingRunner:
    def __init__(self, 
                 agent : TrainableAgent,
                 epochs : int = 10,
                 episodes : int = 100,
                 path     : str = "agent.safetensors"
                 ):
        self.env = Othello(device="cpu")
        self.device           = get_device()
        self.agent            = agent
        self.epochs           = epochs
        self.episodes         = episodes
        self.path             = path

    # ========= 学習指標 =========
        self.history : dict[str, list[float]] = {
            "epoch_average_loss" : [],
        }
    
    def training(self):
        for epoch in tqdm(range(self.epochs),
                        "Training now!"):
            average_loss : float = 0
            cnts         : int   = 0
            for episode in range(self.episodes):
                state = self.env.reset()
                legal_actions = self.env.compute_legal_actions(state)

                action = self.agent.get_action(state, legal_actions)
                experiment : Experiment = self.env.step(action, legal_actions)
                self.agent.observe(experiment)

                # 学習
                metrics : Metrics | None = self.agent.learn()
                
                # 学習指標の更新
                if isinstance(metrics, Metrics):
                    loss = metrics.loss
                    cnts += 1
                    average_loss += (loss - average_loss) / cnts

                if experiment.done:
                    self.agent.end_episode()
                    break

            self.history["epoch_average_loss"].append(average_loss)
        
        # モデルの保存
        self.agent.save(self.path)
        
        # 学習結果の画像などを保存