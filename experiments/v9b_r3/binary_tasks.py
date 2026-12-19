"""Development pairs. Shared XOR semantics expressed four ways. No interpreter at inference."""
from bootstrap_r3 import HERE
from gates import DOMAINS, require, digest
from evaluation import block_overlap
from itertools import combinations

# Each bank contains four lexical frames per domain. Test words are never supplied to training.
FRAMES={
"train":(
("Lamp {a}. Action {b}. Lit?", "Light {a}. Apply {b}. On?", "Switch {a} then {b}. Bright?", "Bulb {a}, command {b}. Lit now?"),
("Odd sum of {a} and {b}?", "Is {a} plus {b} odd?", "Parity of {a} + {b}?", "Add {b} to {a}. Odd?"),
("Python {a} ^ {b}", "Evaluate {b} ^ {a}", "Bit xor: {a} with {b}", "Code output print({a} ^ {b})"),
("Trade {a}. Price {b}. Loss?", "Position {a}. Market {b}. Losing?", "Held {a}. Move {b}. Negative pnl?", "Bet {a}. Price went {b}. Loss?")),
"dev1":(
("Fixture {a}, perform {b}. Glowing?", "State {a}. Command {b}. On now?", "Given {a}, use {b}. Still lit?", "Lamp starts {a}. Next {b}. Ends on?"),
("Is the total {a} + {b} odd?", "Sum parity for {a} with {b}", "Combine {b} and {a}. Odd result?", "Odd after adding {a} to {b}?"),
("Predict {a}^{b} in Python", "Compute xor({b},{a})", "For bits {a},{b} return XOR", "What does print({b}^{a}) show?"),
("Exposure {a}. Quote moved {b}. Loss?", "Book {a} and asset goes {b}. Losing?", "Side {a}, change {b}. Loss made?", "Opened {a}. Then {b}. Pnl negative?")),
"dev2":(
("Is it on after {b} from {a}?", "From {a} execute {b}. Now lit?", "Initial {a}. Run {b}. Light on?", "Signal {a}. Operator {b}. Lit at end?"),
("Does {b} + {a} leave odd parity?", "Count {a}, increase by {b}. Odd?", "Parity when joining {a} to {b}", "Is {a} added to {b} odd?"),
("Output of {a} bitwise xor {b}", "Script x={b}; y={a}; print(x^y)", "Reduce [{a},{b}] via xor", "Result for Python int({b}^{a})"),
("Return below zero for {a} when {b}?", "Take {a}. Afterwards {b}. Lose?", "Asset moved {b}. Did {a} lose?", "With {a} and trend {b}, negative?")),
"retain":(
("Beacon {a} follows instruction {b}. On?", "Indicator {a}. Do {b}. Lit afterwards?", "Starting {a}, choose {b}. Bright now?", "Initially {a}. Send {b}. Illuminated?"),
("Return oddness of {a} plus {b}", "Modulo two of sum {a} and {b}", "After {b} more than {a}, odd?", "Total parity using {a} plus {b}"),
("Apply exclusive or to {a} and {b}", "Read Python ({b})^({a})", "Get {a} XOR {b} as bit", "Trace x={a}; print(x^{b})"),
("For {a}, direction {b}. Red?", "Quote {b} versus {a}. Loss incurred?", "Contract {a}. Underlying {b}. Lose?", "Paper {a} with move {b}. Deficit?"))}

def data():
    result={}
    for split,frames in FRAMES.items():
        records=[]
        for d,group in enumerate(frames):
            for f,template in enumerate(group):
                for j in range(8):
                    i=j%2
                    for k in range(2):
                        a,b=(("off","on")[i],("keep","toggle")[k])
                        y=int(bool(i)!=bool(k))
                        if d==1:
                            a,b=10+20*list(FRAMES).index(split)+j,30+10*f+2*(j//2)+k
                            require((a+b)%2==y,"parity")
                        if d==2:
                            a,b=i,k
                            require((a^b)==y,"bit")
                        if d==3:
                            a,b=("long","short")[i],("up","down")[k]
                            require(((1-2*i)*(1-2*k)<0)==bool(y),"gross move sign")
                        tag=chr(65+j//2)
                        prompt="Case "+tag+". "+template.format(a=a,b=b)
                        records.append((prompt,y,DOMAINS[d],f,j))
        require(len(records)==len({r[0] for r in records})==256,"panel")
        result[split]=records
    for x,y in combinations(result.values(),2):
        block_overlap([r[0] for r in x],[r[0] for r in y])
    return result
