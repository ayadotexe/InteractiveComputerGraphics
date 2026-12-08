import math
from pathlib import Path
import random
from collections import deque
import pygame
from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GLU import gluPerspective, gluLookAt
from OpenGL.GL.shaders import compileProgram, compileShader


# Settings 

WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 750

MAZE_SIZE = 12
CELL_SIZE = 3.0
FLOOR_SIZE = MAZE_SIZE * CELL_SIZE
WALL_HEIGHT = 2.6
WALL_THICKNESS = 0.18

PLAYER_HEIGHT = 1.6
PLAYER_RADIUS = 0.25
MOVE_SPEED = 4.0
MOUSE_SENSITIVITY = 0.15

# Resolve texture paths relative to this Python file
BASE_DIR = Path(__file__).resolve().parent
FLOOR_TEXTURE = BASE_DIR / "textures" / "floor.png"
WALL_TEXTURE = BASE_DIR / "textures" / "wall.png"

ITEM_COLORS = {
    "speed": (0.2, 1.0, 0.35),
    "slow": (1.0, 0.5, 0.1),
    "teleport": (1.0, 0.15, 0.2),
}

# Shaders 

VERTEX_SHADER = """
#version 120

varying vec3 v_position;
varying vec3 v_normal;
varying vec2 v_uv;
varying vec4 v_color;

void main() {
    vec4 position = gl_ModelViewMatrix * gl_Vertex;

    v_position = position.xyz;
    v_normal = normalize(gl_NormalMatrix * gl_Normal);
    v_uv = gl_MultiTexCoord0.xy;
    v_color = gl_Color;

    gl_Position = gl_ProjectionMatrix * position;
}
"""


FRAGMENT_SHADER = """
#version 120

uniform sampler2D u_texture;
uniform int u_textured;
uniform float u_emission;
uniform float u_time;

varying vec3 v_position;
varying vec3 v_normal;
varying vec2 v_uv;
varying vec4 v_color;

void main() {
    vec4 surface = v_color;

    if (u_textured == 1) {
        surface *= texture2D(u_texture, v_uv);
    }

    vec3 normal = normalize(v_normal);

    float distance_to_light = max(length(v_position), 0.001);
    vec3 light_direction = -v_position / distance_to_light;

    float diffuse = max(dot(normal, light_direction), 0.0);

    float attenuation = 1.0 / (
        1.0 + 0.015 * distance_to_light * distance_to_light
    );

    vec3 ambient = vec3(0.42, 0.44, 0.48);

    vec3 lamp = (
        vec3(1.0, 0.95, 0.85) * diffuse * attenuation
    );

    vec3 lit_color = surface.rgb * (ambient + lamp);

    float pulse = 0.88 + 0.12 * sin(u_time * 3.0);
    vec3 emission_color = surface.rgb * pulse;

    vec3 color = mix(
        lit_color,
        emission_color,
        u_emission
    );

    float fog = min(
        0.6,
        1.0 - exp(-0.012 * distance_to_light)
    );

    color = mix(
        color,
        vec3(0.035, 0.055, 0.08),
        fog
    );

    gl_FragColor = vec4(color, surface.a);
}
"""

# Textures 

def load_texture(path):
    if not path.is_file():
        path = BASE_DIR / path.name

    if not path.is_file():
        raise FileNotFoundError(f"Texture not found: {path}")

    image = pygame.image.load(str(path)).convert_alpha()
    width, height = image.get_size()

    # Flip vertically to match OpenGL's texture coordinates
    image_data = pygame.image.tostring(image, "RGBA", True)

    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        image_data,
    )

    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT
    )
    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT
    )
    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR
    )
    glTexParameteri(
        GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR
    )

    return texture_id

# Maze generation 

def generate_maze():
    maze = [
        [
            {"N": True, "E": True, "S": True, "W": True}
            for _ in range(MAZE_SIZE)
        ]
        for _ in range(MAZE_SIZE)
    ]

    # Direction, change in x, change in z, opposite direction
    directions = [
        ("N", 0, -1, "S"),
        ("E", 1, 0, "W"),
        ("S", 0, 1, "N"),
        ("W", -1, 0, "E"),
    ]

    visited = {(0, 0)}
    stack = [(0, 0)]

    while stack:
        x, z = stack[-1]
        choices = []

        for direction, dx, dz, opposite in directions:
            next_x = x + dx
            next_z = z + dz

            inside = (
                0 <= next_x < MAZE_SIZE
                and 0 <= next_z < MAZE_SIZE
            )

            if inside and (next_x, next_z) not in visited:
                choices.append(
                    (direction, next_x, next_z, opposite)
                )

        if not choices:
            # Backtrack when this cell has no unvisited neighbors
            stack.pop()
            continue

        direction, next_x, next_z, opposite = random.choice(
            choices
        )

        # Remove the shared wall from both cells
        maze[z][x][direction] = False
        maze[next_z][next_x][opposite] = False

        visited.add((next_x, next_z))
        stack.append((next_x, next_z))

    return maze


def build_walls(maze):
    walls = []
    half = WALL_THICKNESS / 2

    for z in range(MAZE_SIZE):
        for x in range(MAZE_SIZE):
            left = x * CELL_SIZE
            right = left + CELL_SIZE
            north = z * CELL_SIZE
            south = north + CELL_SIZE

            # North and west capture each internal wall once
            if maze[z][x]["N"]:
                walls.append((
                    left - half,
                    north - half,
                    right + half,
                    north + half,
                ))

            if maze[z][x]["W"]:
                walls.append((
                    left - half,
                    north - half,
                    left + half,
                    south + half,
                ))

            # Complete the outer south and east boundaries
            if z == MAZE_SIZE - 1 and maze[z][x]["S"]:
                walls.append((
                    left - half,
                    south - half,
                    right + half,
                    south + half,
                ))

            if x == MAZE_SIZE - 1 and maze[z][x]["E"]:
                walls.append((
                    right - half,
                    north - half,
                    right + half,
                    south + half,
                ))

    return walls

# Item placement 

def find_solution(maze):
    start = (0, 0)
    finish = (MAZE_SIZE - 1, MAZE_SIZE - 1)

    queue = deque([start])
    parents = {start: None}

    directions = [
        ("N", 0, -1),
        ("E", 1, 0),
        ("S", 0, 1),
        ("W", -1, 0),
    ]

    while queue:
        x, z = queue.popleft()

        if (x, z) == finish:
            break

        for direction, dx, dz in directions:
            if maze[z][x][direction]:
                continue

            neighbor = (x + dx, z + dz)

            if neighbor not in parents:
                parents[neighbor] = (x, z)
                queue.append(neighbor)

    path = []
    current = finish

    while current is not None:
        path.append(current)
        current = parents[current]

    path.reverse()
    return path


def create_items(maze):
    solution = find_solution(maze)
    solution_cells = set(solution)

    # Keep items away from the entrance and finish
    route_candidates = solution[2:-2]

    items = {}

    # Place three speed boosts along the solution route
    for cell in random.sample(
        route_candidates,
        min(3, len(route_candidates)),
    ):
        items[cell] = "speed"

    # Find cells outside the solution route
    side_cells = [
        (x, z)
        for z in range(MAZE_SIZE)
        for x in range(MAZE_SIZE)
        if (x, z) not in solution_cells
    ]

    # A dead end has exactly one open passage
    dead_ends = [
        (x, z)
        for x, z in side_cells
        if sum(
            not wall
            for wall in maze[z][x].values()
        ) == 1
    ]

    for cell in random.sample(
        dead_ends,
        min(3, len(dead_ends)),
    ):
        items[cell] = "teleport"

    slow_candidates = [
        cell for cell in side_cells
        if cell not in items
    ]

    for cell in random.sample(
        slow_candidates,
        min(5, len(slow_candidates)),
    ):
        items[cell] = "slow"

    # Ensure every maze includes all three item types
    for kind in ITEM_COLORS:
        if kind not in items.values():
            available = [
                cell for cell in route_candidates
                if cell not in items
            ]

            if available:
                items[random.choice(available)] = kind

    return items

def create_effect_state():
    return {
        "kind": None,
        "until": 0.0,
        "message": "",
        "message_until": 0.0,
    }

# Collisions 

def position_blocked(x, z, walls):
    if (
        x < PLAYER_RADIUS
        or z < PLAYER_RADIUS
        or x > FLOOR_SIZE - PLAYER_RADIUS
        or z > FLOOR_SIZE - PLAYER_RADIUS
    ):
        return True

    for x0, z0, x1, z1 in walls:
        closest_x = max(x0, min(x, x1))
        closest_z = max(z0, min(z, z1))

        distance_squared = (
            (x - closest_x) ** 2
            + (z - closest_z) ** 2
        )

        if distance_squared < PLAYER_RADIUS ** 2:
            return True

    return False


def move_with_collisions(x, z, move_x, move_z, walls):
    maximum_step = PLAYER_RADIUS / 2

    steps = max(
        1,
        math.ceil(
            max(abs(move_x), abs(move_z)) / maximum_step
        ),
    )

    step_x = move_x / steps
    step_z = move_z / steps

    for _ in range(steps):
        if not position_blocked(x + step_x, z, walls):
            x += step_x

        if not position_blocked(x, z + step_z, walls):
            z += step_z

    return x, z

# Drawing 

def draw_floor(texture_id):
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, texture_id)

    glColor3f(1.0, 1.0, 1.0)

    repeats = MAZE_SIZE

    glBegin(GL_QUADS)

    glNormal3f(0.0, 1.0, 0.0)

    glTexCoord2f(0.0, 0.0)
    glVertex3f(0.0, 0.0, 0.0)

    glTexCoord2f(0.0, repeats)
    glVertex3f(0.0, 0.0, FLOOR_SIZE)

    glTexCoord2f(repeats, repeats)
    glVertex3f(FLOOR_SIZE, 0.0, FLOOR_SIZE)

    glTexCoord2f(repeats, 0.0)
    glVertex3f(FLOOR_SIZE, 0.0, 0.0)

    glEnd()

    glDisable(GL_TEXTURE_2D)

def draw_wall(rectangle):
    x0, z0, x1, z1 = rectangle
    h = WALL_HEIGHT

    faces = [
        # North
        (
            (0, 0, -1),
            0.90,
            (
                (x1, 0, z0),
                (x0, 0, z0),
                (x0, h, z0),
                (x1, h, z0),
            ),
        ),
        # South
        (
            (0, 0, 1),
            0.90,
            (
                (x0, 0, z1),
                (x1, 0, z1),
                (x1, h, z1),
                (x0, h, z1),
            ),
        ),
        # West
        (
            (-1, 0, 0),
            0.75,
            (
                (x0, 0, z0),
                (x0, 0, z1),
                (x0, h, z1),
                (x0, h, z0),
            ),
        ),
        # East
        (
            (1, 0, 0),
            0.75,
            (
                (x1, 0, z1),
                (x1, 0, z0),
                (x1, h, z0),
                (x1, h, z1),
            ),
        ),
        # Top
        (
            (0, 1, 0),
            1.0,
            (
                (x0, h, z1),
                (x1, h, z1),
                (x1, h, z0),
                (x0, h, z0),
            ),
        ),
    ]

    glBegin(GL_QUADS)

    for normal, brightness, points in faces:
        glNormal3fv(normal)
        glColor3f(brightness, brightness, brightness)

        # Scale texture repetition to the face's dimensions
        u_repeat = math.dist(points[0], points[1]) / CELL_SIZE
        v_repeat = math.dist(points[1], points[2]) / CELL_SIZE

        texture_coordinates = (
            (0, 0),
            (u_repeat, 0),
            (u_repeat, v_repeat),
            (0, v_repeat),
        )

        for uv, point in zip(texture_coordinates, points):
            glTexCoord2fv(uv)
            glVertex3fv(point)

    glEnd()


def draw_maze(walls, texture_id):
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, texture_id)

    for rectangle in walls:
        draw_wall(rectangle)

    glDisable(GL_TEXTURE_2D)
    glColor3f(1.0, 1.0, 1.0)


def draw_maze_markers():
    # Teal = entrance
    # Gold = finish
    markers = [
        (0, 0, (0.1, 0.9, 0.8)),
        (
            MAZE_SIZE - 1,
            MAZE_SIZE - 1,
            (1.0, 0.75, 0.1),
        ),
    ]

    half_size = 0.65

    for cell_x, cell_z, color in markers:
        center_x = (cell_x + 0.5) * CELL_SIZE
        center_z = (cell_z + 0.5) * CELL_SIZE

        glColor3fv(color)

        glBegin(GL_QUADS)

        glVertex3f(
            center_x - half_size, 0.015,
            center_z - half_size,
        )
        glVertex3f(
            center_x - half_size, 0.015,
            center_z + half_size,
        )
        glVertex3f(
            center_x + half_size, 0.015,
            center_z + half_size,
        )
        glVertex3f(
            center_x + half_size, 0.015,
            center_z - half_size,
        )

        glEnd()

    glColor3f(1.0, 1.0, 1.0)

# Item drawing 

def draw_item_ring(radius, thickness):
    segments = 40

    glNormal3f(0.0, 1.0, 0.0)

    glBegin(GL_QUAD_STRIP)

    for i in range(segments + 1):
        angle = i * math.tau / segments
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)

        glVertex3f(
            cos_angle * radius,
            0.025,
            sin_angle * radius,
        )
        glVertex3f(
            cos_angle * (radius - thickness),
            0.025,
            sin_angle * (radius - thickness),
        )

    glEnd()


def draw_crystal():
    top = (0.0, 0.45, 0.0)
    bottom = (0.0, -0.45, 0.0)

    middle = [
        (0.28, 0.0, 0.0),
        (0.0, 0.0, 0.28),
        (-0.28, 0.0, 0.0),
        (0.0, 0.0, -0.28),
    ]

    glBegin(GL_TRIANGLES)

    for i in range(4):
        a = middle[i]
        b = middle[(i + 1) % 4]

        for triangle in [(top, b, a), (bottom, a, b)]:
            p0, p1, p2 = triangle

            u = tuple(p1[j] - p0[j] for j in range(3))
            v = tuple(p2[j] - p0[j] for j in range(3))

            normal = (
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            )

            length = math.sqrt(
                sum(value * value for value in normal)
            )

            glNormal3f(
                normal[0] / length,
                normal[1] / length,
                normal[2] / length,
            )

            for point in triangle:
                glVertex3fv(point)

    glEnd()


def draw_items(items, used_items, animation_time):
    glDisable(GL_TEXTURE_2D)

    for (cell_x, cell_z), kind in items.items():
        if (cell_x, cell_z) in used_items:
            continue

        center_x = (cell_x + 0.5) * CELL_SIZE
        center_z = (cell_z + 0.5) * CELL_SIZE

        phase = animation_time * 3 + cell_x + cell_z
        pulse = 0.8 + 0.2 * math.sin(phase)

        color = ITEM_COLORS[kind]
        glColor3f(
            color[0] * pulse,
            color[1] * pulse,
            color[2] * pulse,
        )

        glPushMatrix()
        glTranslatef(center_x, 0.0, center_z)

        draw_item_ring(0.65, 0.09)

        if kind == "speed":
            # Floating rotating green crystal
            bob_height = 0.9 + 0.12 * math.sin(phase)

            glTranslatef(0.0, bob_height, 0.0)
            glRotatef(animation_time * 75, 0.0, 1.0, 0.0)

            draw_crystal()

        elif kind == "teleport":
            # Second ring distinguishes teleport traps
            draw_item_ring(0.42, 0.07)

        glPopMatrix()

    glColor3f(1.0, 1.0, 1.0)

# On-screen display 

def format_time(elapsed):
    total_hundredths = int(elapsed * 100)

    minutes, remainder = divmod(total_hundredths, 6000)
    seconds, hundredths = divmod(remainder, 100)

    return f"{minutes:02d}:{seconds:02d}.{hundredths:02d}"


def draw_text(font, message, x, y, color=(255, 255, 255),
              centered=False):
    text_surface = font.render(message, True, color)

    background = pygame.Surface(
        (
            text_surface.get_width() + 16,
            text_surface.get_height() + 8,
        ),
        pygame.SRCALPHA,
    )
    background.fill((8, 15, 22, 220))
    background.blit(text_surface, (8, 4))

    if centered:
        x -= background.get_width() // 2

    pixels = pygame.image.tostring(background, "RGBA", True)

    glRasterPos2i(
        x,
        WINDOW_HEIGHT - y - background.get_height(),
    )

    glDrawPixels(
        background.get_width(),
        background.get_height(),
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        pixels,
    )


def draw_hud(font, finish_font, player_x, player_z,
             elapsed, complete, mouse_captured, effects):
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_TEXTURE_2D)

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, WINDOW_WIDTH, 0, WINDOW_HEIGHT, -1, 1)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    cell_x = int(player_x // CELL_SIZE) + 1
    cell_z = int(player_z // CELL_SIZE) + 1

    draw_text(
        font,
        f"Time: {format_time(elapsed)}",
        20,
        20,
    )

    draw_text(
        font,
        f"Cell: ({cell_x}, {cell_z}) / {MAZE_SIZE} x {MAZE_SIZE}",
        20,
        60,
    )
    
    if not complete:
        draw_text(
            font,
            "WASD: move | Mouse: look | R: restart | N: new maze | Esc: pause",
            20,
            WINDOW_HEIGHT - 42,
        )
    
    effect_remaining = max(0.0, effects["until"] - elapsed)

    if effect_remaining > 0:
        if effects["kind"] == "speed":
            effect_label = "SPEED BOOST"
            effect_color = (80, 255, 110)
        else:
            effect_label = "SLOWED"
            effect_color = (255, 160, 60)

        draw_text(
            font,
            f"{effect_label}: {effect_remaining:.1f}s",
            20,
            100,
            color=effect_color,
        )

    if elapsed < effects["message_until"]:
        draw_text(
            font,
            effects["message"],
            WINDOW_WIDTH // 2,
            WINDOW_HEIGHT - 90,
            centered=True,
        )

    if complete:
        draw_text(
            finish_font,
            "MAZE COMPLETE!",
            WINDOW_WIDTH // 2,
            WINDOW_HEIGHT // 2 - 60,
            color=(255, 215, 80),
            centered=True,
        )

        draw_text(
            font,
            f"Final time: {format_time(elapsed)}",
            WINDOW_WIDTH // 2,
            WINDOW_HEIGHT // 2 + 5,
            centered=True,
        )
        
        draw_text(
            font,
            "R: replay this maze | N: generate a new maze",
            WINDOW_WIDTH // 2,
            WINDOW_HEIGHT // 2 + 50,
            centered=True,
        )

    elif not mouse_captured:
        draw_text(
            font,
            "Paused - press Esc or click to resume",
            WINDOW_WIDTH // 2,
            WINDOW_HEIGHT // 2,
            centered=True,
        )

    glPopMatrix()

    glMatrixMode(GL_PROJECTION)
    glPopMatrix()

    glMatrixMode(GL_MODELVIEW)

    glDisable(GL_BLEND)
    glEnable(GL_DEPTH_TEST)

# Mouse control 

def set_mouse_capture(captured):
    pygame.event.set_grab(captured)
    pygame.mouse.set_visible(not captured)

    pygame.mouse.get_rel()


# Main  

def main():
    pygame.init()

    try:
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_MAJOR_VERSION, 2
        )
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_MINOR_VERSION, 1
        )
        pygame.display.gl_set_attribute(
            pygame.GL_DEPTH_SIZE, 24
        )

        pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            DOUBLEBUF | OPENGL,
        )

        pygame.display.set_caption(
            "Maze Game"
        )

        glViewport(0, 0, WINDOW_WIDTH, WINDOW_HEIGHT)
        glEnable(GL_DEPTH_TEST)
        glClearColor(0.035, 0.055, 0.08, 1.0)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()

        gluPerspective(
            75.0,
            WINDOW_WIDTH / WINDOW_HEIGHT,
            0.1,
            150.0,
        )

        glMatrixMode(GL_MODELVIEW)

        floor_texture = load_texture(FLOOR_TEXTURE)
        wall_texture = load_texture(WALL_TEXTURE)
        
        shader_program = compileProgram(
            compileShader(VERTEX_SHADER, GL_VERTEX_SHADER),
            compileShader(FRAGMENT_SHADER, GL_FRAGMENT_SHADER),
        )

        shader_uniforms = {
            name: glGetUniformLocation(shader_program, name)
            for name in (
                "u_texture",
                "u_textured",
                "u_emission",
                "u_time",
            )
        }

        maze = generate_maze()
        walls = build_walls(maze)
        
        items = create_items(maze)
        used_items = set()
        effects = create_effect_state()
        
        hud_font = pygame.font.Font(None, 28)
        finish_font = pygame.font.Font(None, 56)

        elapsed_time = 0.0
        maze_complete = False

        # Start in the center of the first maze cell
        player_x = CELL_SIZE / 2
        player_z = CELL_SIZE / 2

        # Yaw turns left/right
        # Pitch looks up/down
        # Face the open passage from the entrance
        yaw = 0.0 if not maze[0][0]["E"] else 90.0
        pitch = 0.0

        clock = pygame.time.Clock()
        running = True
        mouse_captured = True

        set_mouse_capture(True)

        while running:
            frame_time = clock.tick(60) / 1000.0
            dt = min(frame_time, 0.05)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE and not maze_complete:
                        mouse_captured = not mouse_captured
                        set_mouse_capture(mouse_captured)

                    elif event.key in (pygame.K_r, pygame.K_n):
                        # N creates a new maze
                        # R keeps current one and resets
                        if event.key == pygame.K_n:
                            maze = generate_maze()
                            walls = build_walls(maze)
                            items = create_items(maze)
                        
                        # Both R and N restore every item
                        used_items.clear() 
                        effects = create_effect_state()

                        # Return to the entrance
                        player_x = CELL_SIZE / 2
                        player_z = CELL_SIZE / 2

                        # Face the entrance's open passage
                        yaw = 0.0 if not maze[0][0]["E"] else 90.0
                        pitch = 0.0

                        elapsed_time = 0.0
                        maze_complete = False

                        mouse_captured = True
                        set_mouse_capture(True)

                        # Exclude maze-generation time from the new attempt
                        clock.tick()
                        frame_time = 0.0
                        dt = 0.0

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if (
                        event.button == 1
                        and not mouse_captured
                        and not maze_complete
                    ):
                        mouse_captured = True
                        set_mouse_capture(True)

                elif event.type == pygame.WINDOWFOCUSLOST:
                    mouse_captured = False
                    set_mouse_capture(False)

            mouse_dx, mouse_dy = pygame.mouse.get_rel()

            if mouse_captured and not maze_complete:
                elapsed_time += frame_time

                yaw += mouse_dx * MOUSE_SENSITIVITY
                yaw %= 360.0

                pitch -= mouse_dy * MOUSE_SENSITIVITY
                pitch = max(-85.0, min(85.0, pitch))

                yaw_radians = math.radians(yaw)

                forward_x = math.cos(yaw_radians)
                forward_z = math.sin(yaw_radians)

                right_x = -forward_z
                right_z = forward_x

                keys = pygame.key.get_pressed()

                forward_input = (
                    int(keys[pygame.K_w]) - int(keys[pygame.K_s])
                )
                sideways_input = (
                    int(keys[pygame.K_d]) - int(keys[pygame.K_a])
                )

                move_x = (
                    forward_x * forward_input
                    + right_x * sideways_input
                )
                move_z = (
                    forward_z * forward_input
                    + right_z * sideways_input
                )

                move_length = math.hypot(move_x, move_z)

                if move_length > 0:
                    current_speed = MOVE_SPEED

                    if elapsed_time < effects["until"]:
                        if effects["kind"] == "speed":
                            current_speed *= 1.75

                        elif effects["kind"] == "slow":
                            current_speed *= 0.45

                    movement_distance = current_speed * dt

                    displacement_x = (
                        move_x / move_length * movement_distance
                    )
                    displacement_z = (
                        move_z / move_length * movement_distance
                    )

                    player_x, player_z = move_with_collisions(
                        player_x,
                        player_z,
                        displacement_x,
                        displacement_z,
                        walls,
                    )
                    
            # Item activation 

            if mouse_captured and not maze_complete:
                current_cell = (
                    int(player_x // CELL_SIZE),
                    int(player_z // CELL_SIZE),
                )

                if current_cell in items and current_cell not in used_items:
                    center_x = (current_cell[0] + 0.5) * CELL_SIZE
                    center_z = (current_cell[1] + 0.5) * CELL_SIZE

                    distance_to_item = math.hypot(
                        player_x - center_x,
                        player_z - center_z,
                    )

                    if distance_to_item < 0.65:
                        kind = items[current_cell]
                        used_items.add(current_cell)

                        if kind == "speed":
                            effects["kind"] = "speed"
                            effects["until"] = elapsed_time + 7.0
                            effects["message"] = (
                                "Speed boost: Faster movement for 7 seconds."
                            )

                        elif kind == "slow":
                            effects["kind"] = "slow"
                            effects["until"] = elapsed_time + 5.0
                            effects["message"] = (
                                "Reduced movement for 5 seconds."
                            )

                        elif kind == "teleport":
                            player_x = CELL_SIZE / 2
                            player_z = CELL_SIZE / 2

                            yaw = 0.0 if not maze[0][0]["E"] else 90.0
                            pitch = 0.0

                            effects["kind"] = None
                            effects["until"] = 0.0

                            effects["message"] = (
                                "Back to the entrance. "
                                "The timer didn't reset!"
                            )

                        effects["message_until"] = elapsed_time + 4.0
                        
            # Finish detection 

            if not maze_complete:
                current_cell_x = int(player_x // CELL_SIZE)
                current_cell_z = int(player_z // CELL_SIZE)

                if (
                    current_cell_x == MAZE_SIZE - 1
                    and current_cell_z == MAZE_SIZE - 1
                ):
                    maze_complete = True
                    mouse_captured = False
                    set_mouse_capture(False)

            # Camera 

            yaw_radians = math.radians(yaw)
            pitch_radians = math.radians(pitch)

            look_x = (
                math.cos(yaw_radians) * math.cos(pitch_radians)
            )
            look_y = math.sin(pitch_radians)
            look_z = (
                math.sin(yaw_radians) * math.cos(pitch_radians)
            )

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glLoadIdentity()

            gluLookAt(
                player_x,
                PLAYER_HEIGHT,
                player_z,
                player_x + look_x,
                PLAYER_HEIGHT + look_y,
                player_z + look_z,
                0.0,
                1.0,
                0.0,
            )

            # Draw the world with shaders 

            glUseProgram(shader_program)

            glActiveTexture(GL_TEXTURE0)

            glUniform1i(
                shader_uniforms["u_texture"],
                0,
            )

            glUniform1f(
                shader_uniforms["u_time"],
                elapsed_time,
            )

            # Walls and floor get lighting and use their textures
            glUniform1i(
                shader_uniforms["u_textured"],
                1,
            )
            glUniform1f(
                shader_uniforms["u_emission"],
                0.0,
            )

            draw_floor(floor_texture)
            draw_maze(walls, wall_texture)

            # Colored markers and items use pulsing emission
            glUniform1i(
                shader_uniforms["u_textured"],
                0,
            )
            glUniform1f(
                shader_uniforms["u_emission"],
                1.0,
            )

            draw_maze_markers()
            draw_items(items, used_items, elapsed_time)

            glUseProgram(0)
            draw_hud(
                hud_font,
                finish_font,
                player_x,
                player_z,
                elapsed_time,
                maze_complete,
                mouse_captured,
                effects
            )

            pygame.display.flip()

    finally:
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)
        pygame.quit()


if __name__ == "__main__":
    main()