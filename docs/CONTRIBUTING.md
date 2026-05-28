# Contributing to Cortex-bren

Thank you for your interest in contributing!

## Development Setup

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/your-username/Cortex-bren.git
   cd Cortex-bren
   ```
3. Install development dependencies:
   ```bash
   make dev
   ```

## Development Workflow

1. Create a feature branch:
   ```bash
   git checkout -b feature/amazing-feature
   ```

2. Make your changes
3. Run tests:
   ```bash
   make test
   ```
4. Run linter:
   ```bash
   make lint
   ```
5. Commit your changes:
   ```bash
   git commit -m "feat: add amazing feature"
   ```
6. Push to your fork:
   ```bash
   git push origin feature/amazing-feature
   ```
7. Open a Pull Request

## Commit Convention

We use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `style:` Code style (formatting, etc.)
- `refactor:` Code refactoring
- `test:` Adding tests
- `chore:` Maintenance

## Code Style

- Follow PEP 8
- Use type hints
- Write docstrings for public APIs
- Keep functions focused and small

## Testing

- Write tests for all new features
- Maintain >80% code coverage
- Use pytest fixtures for shared setup

## Questions?

Open an issue or start a discussion!
