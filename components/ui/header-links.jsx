import { BookOpen, Github } from "lucide-react";
import { Button } from "@/components/ui/button";

export default function HeaderLinks({ githubUrl, blogUrl }) {
  if (!githubUrl && !blogUrl) return null;

  return (
    <div className="flex flex-wrap justify-end gap-2 px-4 sm:px-6 pt-3 sm:pt-4">
      {blogUrl && (
        <Button
          variant="ghost"
          size="sm"
          asChild
        >
          <a href={blogUrl} target="_blank" rel="noopener noreferrer">
            <BookOpen className="w-4 h-4 mr-2" />
            Blog
          </a>
        </Button>
      )}
      {githubUrl && (
        <Button
          variant="ghost"
          size="sm"
          asChild
        >
          <a href={githubUrl} target="_blank" rel="noopener noreferrer">
            <Github className="w-4 h-4 mr-2" />
            View on GitHub
          </a>
        </Button>
      )}
    </div>
  );
}
