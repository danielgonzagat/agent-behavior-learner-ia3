"""
Agent Behavior Learner Module Wrapper
"""

from agent_behavior_learner import AgentBehaviorLearner

class AgentBehaviorLearnerSystem:
    """Wrapper para Agent Behavior Learner"""

    async def __init__(self):
        self.learner = AgentBehaviorLearner(['explore', 'learn', 'communicate', 'cooperate'])
        self.active = True
        logger.info("🔗 Agent Behavior Learner integrado com IA³")

    async def learn(self, state, action, reward, next_state):
        """Aprende do comportamento"""
        self.learner.learn(state, action, reward, next_state)

    async def choose_action(self, state):
        """Escolhe ação baseada no aprendizado"""
        return await self.learner.choose_action(state)

    async def get_status(self):
        return await {'active': self.active}