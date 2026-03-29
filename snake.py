import pygame
import random

# --- Constants (settings for our game) ---
WIDTH = 640        # window width in pixels
HEIGHT = 480       # window height in pixels
BLOCK = 20         # size of each snake block
FPS = 15           # how fast the game runs

# --- Colors (Red, Green, Blue values) ---
BLACK  = (0,   0,   0)
WHITE  = (255, 255, 255)
GREEN  = (0,   200, 0)
RED    = (200, 0,   0)
GRAY   = (40,  40,  40)

class Snake:
    def __init__(self):
        # Start in CENTER of screen, aligned to grid
        start_x = (WIDTH // 2 // BLOCK) * BLOCK
        start_y = (HEIGHT // 2 // BLOCK) * BLOCK
        self.body = [
            (start_x,          start_y),
            (start_x - BLOCK,  start_y),
            (start_x - BLOCK*2, start_y),
        ]
        self.direction = (BLOCK, 0)  # moving right

    def move(self):
        head_x, head_y = self.body[0]
        dir_x,  dir_y  = self.direction
        new_head = (head_x + dir_x, head_y + dir_y)
        self.body.insert(0, new_head)
        self.body.pop()

    def grow(self):
        self.body.append(self.body[-1])

    def change_direction(self, new_dir):
        opposite = (-self.direction[0], -self.direction[1])
        if new_dir != opposite:
            self.direction = new_dir

    def check_collision(self):
        head = self.body[0]
        if not (0 <= head[0] < WIDTH and 0 <= head[1] < HEIGHT):
            return True
        if head in self.body[1:]:
            return True
        return False
        
class Food:
    def __init__(self):
        self.position = self.random_position()

    def random_position(self):
        cols = WIDTH // BLOCK
        rows = HEIGHT // BLOCK
        x = random.randint(0, cols - 1) * BLOCK
        y = random.randint(0, rows - 1) * BLOCK
        return (x, y)

    def respawn(self):
        self.position = self.random_position()
    
def draw_grid(surface):
    for x in range(0, WIDTH, BLOCK):
        pygame.draw.line(surface, GRAY, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, BLOCK):
        pygame.draw.line(surface, GRAY, (0, y), (WIDTH, y))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake AI")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 24)

    snake = Snake()
    food  = Food()
    score = 0
    running = True

    while running:
        clock.tick(FPS)

        # --- Handle keyboard input ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    snake.change_direction((0, -BLOCK))
                elif event.key == pygame.K_DOWN:
                    snake.change_direction((0, BLOCK))
                elif event.key == pygame.K_LEFT:
                    snake.change_direction((-BLOCK, 0))
                elif event.key == pygame.K_RIGHT:
                    snake.change_direction((BLOCK, 0))

        # --- Update game state ---
        snake.move()

        if snake.body[0] == food.position:
            snake.grow()
            food.respawn()
            score += 1

        if snake.check_collision():
            snake = Snake()
            food = Food()
            score = 0
            print("💀 Died! Restarting...")

        # --- Draw everything ---
        screen.fill(BLACK)
        draw_grid(screen)

        for block in snake.body:
            pygame.draw.rect(screen, GREEN, (*block, BLOCK-2, BLOCK-2))

        pygame.draw.rect(screen, RED, (*food.position, BLOCK-2, BLOCK-2))

        score_text = font.render(f"Score: {score}", True, WHITE)
        screen.blit(score_text, (10, 10))

        pygame.display.flip()

    pygame.quit()
    print(f"Game over! Final score: {score}")

if __name__ == "__main__":
    main()