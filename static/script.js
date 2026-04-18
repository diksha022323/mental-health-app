document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('assessment-form');
    const progressBar = document.getElementById('progress-bar');
    const radioInputs = document.querySelectorAll('input[type="radio"]');
    
    // Calculate total number of questions based on unique names
    const questionNames = new Set(Array.from(radioInputs).map(input => input.name));
    const totalQuestions = questionNames.size;
    
    // Array to track answered questions
    let answeredQuestions = new Set();
    
    radioInputs.forEach(input => {
        input.addEventListener('change', (e) => {
            // Add the question name to answered set
            answeredQuestions.add(e.target.name);
            
            // Calculate percentage
            const percentage = (answeredQuestions.size / totalQuestions) * 100;
            
            // Update progress bar
            progressBar.style.width = `${percentage}%`;
        });
    });
    
    form.addEventListener('submit', (e) => {
        if (answeredQuestions.size < totalQuestions) {
            e.preventDefault();
            alert(`Please answer all questions. You have answered ${answeredQuestions.size} out of ${totalQuestions}.`);
            
            // Highlight unanswered questions
            questionNames.forEach(name => {
                if (!answeredQuestions.has(name)) {
                    const group = document.querySelector(`input[name="${name}"]`).closest('.question-group');
                    group.style.borderColor = 'rgba(239, 68, 68, 0.5)';
                    setTimeout(() => {
                        group.style.borderColor = 'transparent';
                    }, 2000);
                }
            });
        }
    });
});
