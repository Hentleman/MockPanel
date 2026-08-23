from app.main import main
from dotenv import load_dotenv

load_dotenv()

if __name__ == '__main__':
    import agent.graph as graph
    graph.run_cli()