import pygame
import numpy as np
import matplotlib.pyplot as plt
from snake import Snake, Food, WIDTH, HEIGHT, BLOCK, GREEN, RED, BLACK, GRAY
from agent import Agent
from model import NeuralNetwork

def draw_grid(surface):
    for x in range(0, WIDTH, BLOCK):
        pygame.draw.line(surface, GRAY, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, BLOCK):
        pygame.draw.line(surface, GRAY, (0, y), (WIDTH, y))

def get_action(snake, direction_index):
    directions = [(BLOCK,0), (0,-BLOCK), (-BLOCK,0), (0,BLOCK)]

    if   snake.direction == (BLOCK,  0):  current = 0
    elif snake.direction == (0, -BLOCK):  current = 1
    elif snake.direction == (-BLOCK, 0):  current = 2
    else:                                 current = 3

    if   direction_index == 0: new = current
    elif direction_index == 1: new = (current - 1) % 4
    else:                      new = (current + 1) % 4

    return directions[new]

def run_training():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake AI - Training")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    agent = Agent()
    brain = NeuralNetwork()

    scores  = []
    record  = 0
    game_number = 0
    epsilon = 1.0   # start fully random

    snake = Snake()
    food  = Food()
    score = 0
    steps = 0
    max_steps = 100 + len(snake.body) * 10

    print("🧠 Training started with Experience Replay!")
    print("Watch the Record column — it should keep climbing...\n")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # --- AI sees world ---
        state = agent.get_state(snake, food)

        # --- AI decides ---
        if np.random.random() < epsilon:
            action = np.random.randint(0, 3)
        else:
            action = brain.predict(state)

        # --- Apply action ---
        new_direction = get_action(snake, action)
        snake.change_direction(new_direction)
        snake.move()
        steps += 1

        # --- Reward ---
        reward = 0
        done   = False

        if snake.body[0] == food.position:
            reward = 10
            score += 1
            snake.grow()
            food.respawn()
            steps = 0
            max_steps = 100 + len(snake.body) * 10

        if snake.check_collision() or steps >= max_steps:
            reward = -10
            done   = True

        # --- Store experience in memory ---
        next_state = agent.get_state(snake, food)
        brain.remember(state, action, reward, next_state, done)

        # --- Learn from a batch of memories ---
        brain.replay()

        # --- Reset if done ---
        if done:
            game_number += 1
            scores.append(score)

            if score > record:
                record = score
                print(f"🏆 NEW RECORD! Game {game_number} | Score: {score}")

            # Decay epsilon — less random over time
            epsilon = max(0.01, epsilon * 0.997)

            if game_number % 10 == 0:
                avg = np.mean(scores[-10:])
                print(f"Game {game_number:4d} | Score: {score:3d} | Record: {record:3d} | Avg(10): {avg:.1f} | Explore: {epsilon:.3f}")

            snake = Snake()
            food  = Food()
            score = 0
            steps = 0
            max_steps = 100 + len(snake.body) * 10

        # --- Draw ---
        screen.fill(BLACK)
        draw_grid(screen)

        for block in snake.body:
            pygame.draw.rect(screen, GREEN, (*block, BLOCK-2, BLOCK-2))

        pygame.draw.rect(screen, RED, (*food.position, BLOCK-2, BLOCK-2))

        info1 = font.render(f"Game: {game_number}  Score: {score}  Record: {record}", True, (255,255,255))
        info2 = font.render(f"Exploring: {epsilon:.3f}  Memory: {len(brain.memory)}", True, (180,180,180))
        screen.blit(info1, (10, 10))
        screen.blit(info2, (10, 35))

        pygame.display.flip()
        clock.tick(60)  # faster training

    # --- Graph ---
    pygame.quit()
    if scores:
        plt.figure(figsize=(10, 5))
        plt.plot(scores, alpha=0.3, color='blue', label='Score')
        window = min(20, len(scores))
        if len(scores) >= window:
            avg = np.convolve(scores, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(scores)), avg, color='red', linewidth=2, label=f'Avg({window})')
        plt.title("Snake AI Learning 🧠")
        plt.xlabel("Game")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True)
        plt.savefig("progress.png")
        plt.show()
        print(f"\n✅ Done! Best score: {record}")

run_training()