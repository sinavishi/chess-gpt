"""play white against the model
python app.py"""
import chess
import chess.svg
import gradio as gr

from model import load

model = load()


def draw(board):
    """board, svg picture in html"""
    return f'<div style="max-width:420px">{chess.svg.board(board, size=420)}</div>'


def play(user, moves):
    """play your move, then the model's, returns (picture, moves, message, textbox)"""
    # rebuild the board by replaying all moves so far
    board = chess.Board()
    for m in moves:
        board.push_san(m)

    if board.is_game_over():
        return draw(board), moves, "The game is over. Press New game.", ""

    # check your move
    try:
        move = board.parse_san(user.strip())
        if not move:  # null move such as "--"
            raise ValueError
        san = board.san(move)
    except ValueError:
        return draw(board), moves, "Illegal or unreadable move.", user

    board.push_san(san)
    moves = moves + [san]
    note = "Game over: " + board.result()

    if not board.is_game_over():
        # model sees text like ";e4 e5 Nf3 "- inside, shape (1, t), t = characters
        guess = model.move(";" + " ".join(moves) + " ")
        try:
            reply = board.parse_san(guess)
            note = "Model played " + guess
        except ValueError:
            # illegal guess, play the first legal move
            reply = next(iter(board.legal_moves))
            note = f"Model tried illegal '{guess}', played {board.san(reply)} instead"
        moves = moves + [board.san(reply)]
        board.push(reply)

        # the model's move can end the game too
        if board.is_game_over():
            note += ". Game over: " + board.result()

    return draw(board), moves, note, ""  # "" clears the textbox


def new_game():
    return draw(chess.Board()), [], "", ""


with gr.Blocks() as demo:
    state = gr.State([])                        # list of moves so far
    view = gr.HTML(draw(chess.Board()))
    box = gr.Textbox(label="Your move (SAN), then press Enter")
    msg = gr.Markdown()
    box.submit(play, [box, state], [view, state, msg, box])
    gr.Button("New game").click(new_game, None, [view, state, msg, box])

if __name__ == "__main__":
    demo.launch()
    #demo.launch(share=True)