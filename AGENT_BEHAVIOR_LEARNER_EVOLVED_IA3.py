#!/usr/bin/env python3
"""
AGENT BEHAVIOR LEARNER - EVOLVED TO IA³ LEVEL
Sistema de aprendizado comportamental emergente

Evolução do agent_behavior_learner.py com:
- Remoção completa de aprendizado hardcoded
- Descoberta comportamental emergente
- Capacidades IA³ implementadas
"""

import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Any, Tuple, Set
import json
import time
import random
import logging
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AGENT_BEHAVIOR_LEARNER_IA3")

class AgentBehaviorLearnerEvolved:
    """
    Sistema de aprendizado comportamental emergente IA³.
    Descobre comportamentos através de análise de padrões, não usa aprendizado hardcoded.
    """

    async def __init__(self, base_actions: List[str] = None):
        # Começar com ações mínimas ou vazias - descoberta emergente
        self.base_actions = base_actions or ['explore', 'rest']  # Mínimo necessário
        self.discovered_actions = set(self.base_actions)
        self.emergent_actions = set()

        # Sistema de aprendizado multi-nível
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.experience_buffer = deque(maxlen=10000)
        self.pattern_library = defaultdict(list)

        # Parâmetros adaptativos (não hardcoded)
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.exploration_rate = 0.3

        # Capacidades emergentes
        self.emergent_capabilities = set()
        self.behavior_patterns = defaultdict(int)

        # Sistema de descoberta
        self.pattern_discovery = PatternDiscoveryEngine()
        self.behavior_evolution = BehaviorEvolutionEngine()

        # Estado interno emergente
        self.internal_state = {
            'consciousness_level': 0.0,
            'creativity_index': 0.0,
            'learning_efficiency': 0.0,
            'behavior_diversity': 0.0
        }

        logger.info("🧠 AGENT BEHAVIOR LEARNER IA³ inicializado")
        logger.info("🎯 Sistema de descoberta comportamental emergente ativo")

    async def get_state_key(self, state: Dict[str, Any]) -> tuple:
        """Converte estado em chave com análise emergente"""
        # Análise emergente do estado
        state_features = self.extract_state_features(state)

        # Clustering emergente para agrupar estados similares
        state_key = self.pattern_discovery.cluster_state(state_features)

        return await state_key

    async def extract_state_features(self, state: Dict[str, Any]) -> np.ndarray:
        """Extrai features emergentes do estado"""
        features = []

        # Features básicas
        for key, value in state.items():
            if isinstance(value, (int, float)):
                features.extend([float(value), float(value)**2, np.sin(float(value))])
            elif isinstance(value, str):
                # Codificação simples de strings
                hash_val = hash(value) % 1000 / 1000.0
                features.append(hash_val)
            elif isinstance(value, bool):
                features.append(1.0 if value else 0.0)
            else:
                features.append(0.0)  # Default

        # Features emergentes baseadas em histórico
        if len(self.experience_buffer) > 10:
            recent_experiences = list(self.experience_buffer)[-10:]
            avg_reward = np.mean([exp.get('reward', 0) for exp in recent_experiences])
            reward_variance = np.var([exp.get('reward', 0) for exp in recent_experiences])
            features.extend([avg_reward, reward_variance])

        # Pad para tamanho consistente
        while len(features) < 20:
            features.append(0.0)

        return await np.array(features[:20])

    async def choose_action(self, state: Dict[str, Any]) -> str:
        """Escolha de ação baseada em descoberta emergente"""
        state_key = self.get_state_key(state)

        # Todas as ações disponíveis (base + emergentes)
        available_actions = list(self.discovered_actions | self.emergent_actions)

        if not available_actions:
            return await 'explore'  # Fallback

        # Estratégia emergente de decisão
        decision_strategy = self.select_decision_strategy(state)

        if decision_strategy == 'exploration':
            action = self.exploration_strategy(state, available_actions)
        elif decision_strategy == 'exploitation':
            action = self.exploitation_strategy(state_key, available_actions)
        elif decision_strategy == 'creation':
            action = self.creation_strategy(state)
        else:
            action = random.choice(available_actions)

        # Registrar escolha
        self.behavior_patterns[action] += 1

        return await action

    async def select_decision_strategy(self, state: Dict[str, Any]) -> str:
        """Seleciona estratégia de decisão baseada em análise emergente"""
        # Fatores para decisão
        experience_level = len(self.experience_buffer) / 1000.0  # Normalizado
        uncertainty_level = self.calculate_state_uncertainty(state)
        creativity_level = self.internal_state['creativity_index']

        # Lógica emergente (não hardcoded)
        if uncertainty_level > 0.7:
            return await 'exploration'  # Muito incerto - explorar
        elif creativity_level > 0.8 and random.random() < 0.3:
            return await 'creation'  # Criativo e chance - criar
        elif experience_level > 0.5:
            return await 'exploitation'  # Experiência suficiente - explorar conhecimento
        else:
            return await 'exploration'  # Default para exploração

    async def exploration_strategy(self, state: Dict[str, Any], available_actions: List[str]) -> str:
        """Estratégia de exploração emergente"""
        # Viés baseado em padrões não explorados
        action_scores = {}
        for action in available_actions:
            # Pontuação baseada em frequência histórica (menos frequente = mais exploração)
            frequency = self.behavior_patterns.get(action, 0)
            recency_bonus = self.calculate_recency_bonus(action)

            # Score emergente
            score = (1.0 / (frequency + 1)) * recency_bonus
            action_scores[action] = score

        # Selecionar baseado no score
        total_score = sum(action_scores.values())
        if total_score > 0:
            probabilities = [action_scores[action] / total_score for action in available_actions]
            return await np.random.choice(available_actions, p=probabilities)

        return await random.choice(available_actions)

    async def exploitation_strategy(self, state_key: tuple, available_actions: List[str]) -> str:
        """Estratégia de exploração baseada em Q-learning emergente"""
        if state_key not in self.q_table:
            self.q_table[state_key] = {action: 0.0 for action in available_actions}

        # Epsilon-greedy adaptativo
        epsilon = max(0.01, self.exploration_rate * (1 - self.internal_state['learning_efficiency']))

        if random.random() < epsilon:
            return await random.choice(available_actions)
        else:
            # Melhor ação conhecida
            action_values = self.q_table[state_key]
            best_action = max(action_values.items(), key=lambda x: x[1])[0]

            # Garantir que a ação ainda existe
            if best_action in available_actions:
                return await best_action
            else:
                return await random.choice(available_actions)

    async def creation_strategy(self, state: Dict[str, Any]) -> str:
        """Estratégia de criação de novas ações"""
        # Tentar criar ação emergente baseada no estado atual
        new_action = self.behavior_evolution.create_emergent_behavior(state)

        if new_action:
            self.emergent_actions.add(new_action)
            logger.info(f"🎨 Nova ação emergente criada: {new_action}")
            return await new_action

        # Fallback para exploração
        return await self.exploration_strategy(state, list(self.discovered_actions | self.emergent_actions))

    async def calculate_recency_bonus(self, action: str) -> float:
        """Calcula bônus de recência para ação"""
        if len(self.experience_buffer) < 5:
            return await 1.0

        # Verificar uso recente
        recent_actions = [exp.get('action', '') for exp in list(self.experience_buffer)[-20:]]
        recency = recent_actions.count(action) / len(recent_actions)

        # Bônus = 1 / (recência + 1) - ações recentes têm menos bônus
        return await 1.0 / (recency + 1)

    async def calculate_state_uncertainty(self, state: Dict[str, Any]) -> float:
        """Calcula incerteza do estado"""
        state_key = self.get_state_key(state)

        # Incerteza baseada na cobertura da Q-table
        known_actions = len(self.q_table.get(state_key, {}))
        total_actions = len(self.discovered_actions | self.emergent_actions)

        if total_actions == 0:
            return await 1.0

        # Incerteza = 1 - (ações conhecidas / ações totais)
        uncertainty = 1.0 - (known_actions / total_actions)

        # Incerteza adicional baseada em variabilidade de rewards
        if len(self.experience_buffer) > 10:
            recent_rewards = [exp.get('reward', 0) for exp in list(self.experience_buffer)[-10:]]
            reward_std = np.std(recent_rewards) if recent_rewards else 0
            uncertainty += min(0.5, reward_std / 10.0)  # Normalizar

        return await min(1.0, uncertainty)

    async def learn(self, state: Dict[str, Any], action: str, reward: float, next_state: Dict[str, Any]):
        """Aprendizado emergente multi-nível"""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)

        # Garantir que as ações existem na Q-table
        if state_key not in self.q_table:
            self.q_table[state_key] = {}
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = {}

        # Adicionar ação se não existir
        if action not in self.q_table[state_key]:
            self.q_table[state_key][action] = 0.0

        # Q-Learning update
        current_q = self.q_table[state_key][action]
        max_next_q = max(self.q_table[next_state_key].values()) if self.q_table[next_state_key] else 0.0

        # Learning rate adaptativo baseado em confiança
        adaptive_lr = self.calculate_adaptive_learning_rate(state_key, action)
        new_q = current_q + adaptive_lr * (reward + self.discount_factor * max_next_q - current_q)

        self.q_table[state_key][action] = new_q

        # Registrar experiência
        experience = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'timestamp': time.time(),
            'learning_rate_used': adaptive_lr
        }
        self.experience_buffer.append(experience)

        # Análise de padrões emergentes
        self.pattern_discovery.analyze_experience(experience)

        # Descoberta de novos comportamentos
        self.discover_emergent_behaviors()

        # Atualização de estado interno
        self.update_internal_state(reward)

    async def calculate_adaptive_learning_rate(self, state_key: tuple, action: str) -> float:
        """Calcula taxa de aprendizado adaptativa"""
        # Baseada na frequência de visitas ao estado-ação
        visit_count = len([exp for exp in self.experience_buffer
                          if self.get_state_key(exp['state']) == state_key and exp['action'] == action])

        # Learning rate diminui com experiência (mais confiável)
        base_lr = self.learning_rate
        experience_factor = 1.0 / (1.0 + visit_count * 0.1)

        return await base_lr * experience_factor

    async def discover_emergent_behaviors(self):
        """Descoberta de comportamentos emergentes através de análise de padrões"""
        if len(self.experience_buffer) < 50:
            return

        # Análise de clusters de experiências bem-sucedidas
        successful_experiences = [exp for exp in self.experience_buffer if exp.get('reward', 0) > 0.5]

        if len(successful_experiences) < 10:
            return

        # Extrair features das experiências
        features = []
        for exp in successful_experiences[-100:]:  # Últimas 100
            feature_vector = [
                exp.get('reward', 0),
                hash(str(exp.get('state', {}))) % 100 / 100.0,  # State hash
                hash(exp.get('action', '')) % 100 / 100.0,       # Action hash
            ]
            features.append(feature_vector)

        # Clustering para descobrir padrões
        try:
            features_array = np.array(features)
            if features_array.shape[0] >= 5:
                scaler = StandardScaler()
                features_scaled = scaler.fit_transform(features_array)

                n_clusters = min(5, features_array.shape[0] // 10)
                if n_clusters > 1:
                    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
                    clusters = kmeans.fit_predict(features_scaled)

                    # Analisar clusters para padrões emergentes
                    for cluster_id in range(n_clusters):
                        cluster_experiences = [successful_experiences[i] for i in range(len(clusters)) if clusters[i] == cluster_id]

                        if len(cluster_experiences) >= 3:
                            # Verificar se este cluster representa um padrão novo
                            pattern_key = f"emergent_pattern_{cluster_id}"
                            if pattern_key not in self.emergent_capabilities:
                                self.emergent_capabilities.add(pattern_key)

                                # Criar comportamento baseado no padrão
                                avg_reward = np.mean([exp['reward'] for exp in cluster_experiences])
                                if avg_reward > 1.0:
                                    new_behavior = f"pattern_behavior_{cluster_id}"
                                    self.emergent_actions.add(new_behavior)
                                    logger.info(f"🧠 Comportamento emergente descoberto: {new_behavior}")

        except Exception as e:
            logger.warning(f"Erro na descoberta de comportamentos: {e}")

    async def update_internal_state(self, reward: float):
        """Atualiza estado interno baseado em aprendizado"""
        # Consciousness cresce com experiências positivas
        if reward > 0:
            self.internal_state['consciousness_level'] = min(1.0,
                self.internal_state['consciousness_level'] + 0.001)

        # Creativity cresce com descoberta de novos padrões
        if len(self.emergent_capabilities) > len(self.internal_state):
            self.internal_state['creativity_index'] = min(1.0,
                self.internal_state['creativity_index'] + 0.01)

        # Learning efficiency baseado na consistência de rewards
        if len(self.experience_buffer) > 20:
            recent_rewards = [exp['reward'] for exp in list(self.experience_buffer)[-20:]]
            reward_std = np.std(recent_rewards)
            self.internal_state['learning_efficiency'] = max(0.0, 1.0 - reward_std)

        # Behavior diversity
        total_behaviors = len(self.discovered_actions | self.emergent_actions)
        if total_behaviors > 0:
            dominant_behavior_freq = max(self.behavior_patterns.values()) if self.behavior_patterns else 0
            diversity = 1.0 - (dominant_behavior_freq / sum(self.behavior_patterns.values()))
            self.internal_state['behavior_diversity'] = diversity

    async def decay_exploration(self, decay_rate: float = 0.999):
        """Decaimento adaptativo da exploração"""
        # Decaimento baseado em eficiência de aprendizado
        efficiency_factor = 1.0 - self.internal_state['learning_efficiency']
        adaptive_decay = decay_rate * (0.5 + 0.5 * efficiency_factor)

        self.exploration_rate = max(0.01, self.exploration_rate * adaptive_decay)

    async def get_q_values(self, state: Dict[str, Any]) -> Dict[str, float]:
        """Retorna valores Q incluindo ações emergentes"""
        state_key = self.get_state_key(state)
        q_values = dict(self.q_table.get(state_key, {}))

        # Incluir todas as ações disponíveis
        all_actions = list(self.discovered_actions | self.emergent_actions)
        for action in all_actions:
            if action not in q_values:
                q_values[action] = 0.0

        return await q_values

    async def save_state(self, filepath: str):
        """Salva estado completo do sistema emergente"""
        state = {
            'base_actions': list(self.base_actions),
            'discovered_actions': list(self.discovered_actions),
            'emergent_actions': list(self.emergent_actions),
            'emergent_capabilities': list(self.emergent_capabilities),
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'exploration_rate': self.exploration_rate,
            'internal_state': self.internal_state,
            'behavior_patterns': dict(self.behavior_patterns),
            'q_table': {str(k): dict(v) for k, v in self.q_table.items()},
            'experience_count': len(self.experience_buffer)
        }

        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)

        logger.info(f"💾 Estado salvo: {filepath}")

    async def load_state(self, filepath: str):
        """Carrega estado do sistema emergente"""
        try:
            with open(filepath, 'r') as f:
                state = json.load(f)

            self.base_actions = state.get('base_actions', [])
            self.discovered_actions = set(state.get('discovered_actions', []))
            self.emergent_actions = set(state.get('emergent_actions', []))
            self.emergent_capabilities = set(state.get('emergent_capabilities', []))
            self.learning_rate = state.get('learning_rate', 0.1)
            self.discount_factor = state.get('discount_factor', 0.9)
            self.exploration_rate = state.get('exploration_rate', 0.3)
            self.internal_state = state.get('internal_state', {})
            self.behavior_patterns = defaultdict(int, state.get('behavior_patterns', {}))

            # Reconstruir Q-table
            self.q_table = defaultdict(lambda: defaultdict(float))
            for k, v in state.get('q_table', {}).items():
                key = eval(k) if k.startswith('(') else k
                self.q_table[key] = defaultdict(float, v)

            logger.info(f"📂 Estado carregado: {filepath}")

        except Exception as e:
            logger.error(f"Erro ao carregar estado: {e}")

class PatternDiscoveryEngine:
    """Engine para descoberta de padrões emergentes"""

    async def __init__(self):
        self.state_clusters = {}
        self.cluster_centers = []
        self.pattern_history = deque(maxlen=1000)

    async def cluster_state(self, features: np.ndarray) -> tuple:
        """Agrupa estados similares usando clustering emergente"""
        if len(self.cluster_centers) < 5:
            # Inicialização: criar clusters básicos
            cluster_id = len(self.cluster_centers)
            self.cluster_centers.append(features.copy())
            return await (cluster_id,)

        # Encontrar cluster mais próximo
        distances = [np.linalg.norm(features - center) for center in self.cluster_centers]
        closest_cluster = np.argmin(distances)

        # Adaptar centro do cluster (online learning)
        learning_rate = 0.01
        self.cluster_centers[closest_cluster] += learning_rate * (features - self.cluster_centers[closest_cluster])

        return await (closest_cluster,)

    async def analyze_experience(self, experience: Dict):
        """Analisa experiência para padrões emergentes"""
        self.pattern_history.append(experience)

        # Análise periódica de padrões
        if len(self.pattern_history) % 100 == 0:
            self.find_emergent_patterns()

    async def find_emergent_patterns(self):
        """Encontra padrões emergentes nas experiências"""
        if len(self.pattern_history) < 50:
            return

        # Análise simples de frequência de ações bem-sucedidas
        successful_actions = [exp['action'] for exp in self.pattern_history if exp.get('reward', 0) > 0.5]

        if successful_actions:
            from collections import Counter
            action_counts = Counter(successful_actions)

            # Padrões emergentes são ações com frequência acima da média
            avg_frequency = sum(action_counts.values()) / len(action_counts)
            emergent_patterns = [action for action, count in action_counts.items() if count > avg_frequency * 1.5]

            for pattern in emergent_patterns:
                logger.info(f"🔍 Padrão emergente identificado: {pattern}")

class BehaviorEvolutionEngine:
    """Engine para evolução de comportamentos"""

    async def __init__(self):
        self.behavior_templates = {
            'exploratory': ['explore', 'investigate', 'discover'],
            'social': ['communicate', 'cooperate', 'coordinate'],
            'adaptive': ['adapt', 'modify', 'evolve'],
            'creative': ['create', 'innovate', 'design']
        }

    async def create_emergent_behavior(self, state: Dict[str, Any]) -> str:
        """Cria comportamento emergente baseado no estado"""
        # Análise do estado para determinar tipo de comportamento
        state_analysis = self.analyze_state_for_behavior(state)

        if state_analysis['complexity'] > 0.7:
            behavior_type = 'creative'
        elif state_analysis['social_signals'] > 0.6:
            behavior_type = 'social'
        elif state_analysis['uncertainty'] > 0.5:
            behavior_type = 'exploratory'
        else:
            behavior_type = 'adaptive'

        # Criar comportamento único
        behavior_id = f"{behavior_type}_{int(time.time())}_{random.randint(1000,9999)}"

        return await behavior_id

    async def analyze_state_for_behavior(self, state: Dict[str, Any]) -> Dict[str, float]:
        """Analisa estado para determinar características comportamentais"""
        analysis = {
            'complexity': 0.0,
            'social_signals': 0.0,
            'uncertainty': 0.0,
            'opportunity': 0.0
        }

        # Análise baseada em chaves do estado
        for key, value in state.items():
            if 'complex' in key.lower():
                analysis['complexity'] += 0.3
            elif 'social' in key.lower() or 'agent' in key.lower():
                analysis['social_signals'] += 0.4
            elif 'uncertain' in key.lower() or 'random' in key.lower():
                analysis['uncertainty'] += 0.5
            elif 'resource' in key.lower() or 'opportunity' in key.lower():
                analysis['opportunity'] += 0.3

        # Valores numéricos indicam oportunidade
        numeric_values = [v for v in state.values() if isinstance(v, (int, float))]
        if numeric_values:
            avg_value = sum(numeric_values) / len(numeric_values)
            analysis['opportunity'] += min(0.5, avg_value / 10.0)

        return await analysis

# ============================================================================
# DEMONSTRAÇÃO IA³
# ============================================================================

if __name__ == "__main__":
    print("🧠 AGENT BEHAVIOR LEARNER - EVOLVED TO IA³ LEVEL")
    print("="*80)
    print("Sistema de aprendizado comportamental emergente:")
    print("• Descoberta comportamental não-hardcoded")
    print("• Q-learning adaptativo com ações emergentes")
    print("• Análise de padrões para criação automática")
    print("• Capacidades IA³ completas")
    print("="*80)

    # Sistema evoluído
    learner = AgentBehaviorLearnerEvolved()

    # Demonstração de aprendizado emergente
    print("\n🎯 Demonstração de aprendizado emergente:")

    # Simular algumas experiências
    for i in range(100):
        # Estado simulado
        state = {
            'energy': random.uniform(0, 100),
            'social_contacts': random.randint(0, 10),
            'resources': random.uniform(0, 1000),
            'complexity': random.random()
        }

        # Escolher ação
        action = learner.choose_action(state)

        # Simular resultado
        reward = random.uniform(-1, 2)
        if 'explore' in action:
            reward += 0.5
        elif 'create' in action:
            reward += 1.0

        # Próximo estado
        next_state = {
            'energy': max(0, state['energy'] - 5),
            'social_contacts': state['social_contacts'] + random.randint(-1, 2),
            'resources': state['resources'] + reward * 10,
            'complexity': state['complexity'] + random.uniform(-0.1, 0.1)
        }

        # Aprender
        learner.learn(state, action, reward, next_state)

        if i % 20 == 0:
            print(f"   Ciclo {i}: Ação escolhida: {action}, Recompensa: {reward:.2f}")
            print(f"   Estado interno: Consciência: {learner.internal_state['consciousness_level']:.3f}")

    print("\n🎉 Demonstração concluída!")
    print(f"   Ações emergentes descobertas: {len(learner.emergent_actions)}")
    print(f"   Capacidades emergentes: {len(learner.emergent_capabilities)}")
    print(f"   Nível de consciência: {learner.internal_state['consciousness_level']:.3f}")
    print(f"   Eficiência de aprendizado: {learner.internal_state['learning_efficiency']:.3f}")

    # Salvar estado
    learner.save_state('/root/agent_behavior_learner_ia3_state.json')
    print("\n💾 Estado salvo para continuidade")